//! Bounded, context-guided feasibility search around an infeasible assignment.
//!
//! A neighborhood releases WHOLE decision blocks (JobChoice, anonymous
//! ChoiceGroup, or unowned binary), freezes the exterior, and retains every
//! original row. Candidate width grows through useful moves and their blockers; inside each
//! candidate neighborhood, a separate semantic radius bounds changed blocks.
//! KEEP/CHANGE branching and centered node priority retain the repaired seed as
//! the search center. A local LP row enforces the radius; OMMX is not rewritten.
//!
//! Row intervals are necessary feasibility checks, never feasibility proofs.
//! A local infeasibility proof is never exported as a global certificate.
//! Only a complete, original-model-validated incumbent leaves this module.
use crate::{
    bnb::{self, CenteredNeighborhood, FEASIBILITY_TOL, Options, SearchReport, Termination},
    constructive::HeuristicState,
    lifted::LiftedModel,
    lp::{Bounds, ResidualLpSize, ResidualSeed},
    search_budget::{Deadline, timed_out},
};
use anyhow::{Context, Result, ensure};
use ommx::{ATol, Equality, Evaluate, Instance, Kind, v1::State};
use serde_json::{Value, json};
use std::{collections::{BTreeMap, BTreeSet}, time::Instant};

#[derive(Debug, Clone, Copy)]
pub struct RestrictedReoptConfig {
    /// Covers validation, planning, LP setup, all attempts and final validation.
    pub time_limit: f64,
    /// Number of candidate-width stages (each can try several change radii).
    pub max_attempts: usize,
    /// Independent radius ladder, restarted for each candidate neighborhood.
    pub initial_max_changes: usize,
    pub max_changes: usize,
    pub max_radius_attempts: usize,
    pub initial_max_blocks: usize,
    pub max_blocks: usize,
    pub initial_max_free_variables: usize,
    pub max_free_variables: usize,
    pub initial_node_limit: u64,
    pub max_node_limit: u64,
    /// Total width-stage budget: planning, neighborhood/radius setup and search.
    /// Shared model preparation is paid once from the overall reopt budget.
    pub initial_attempt_seconds: f64,
    pub max_attempt_seconds: f64,
    /// Attempt zero is canonical; later equal-score choices use seed + attempt.
    pub diversify_ties: bool,
    /// Bounded tracing of destination overloads across all original row families.
    pub max_blocker_depth: usize,
    pub max_escape_moves: usize,
    pub max_blockers_per_row: usize,
    /// Work cap per neighborhood plan, including candidate-effect scans.
    pub planning_work_limit: u64,
    /// Separate coherent paths per candidate; paths are never unioned together.
    pub max_witnesses_per_block: usize,
    pub max_path_rows: usize,
    /// On the last width stage, release all blocks only if the entire movable
    /// problem fits the caps. Never pad a large neighborhood with unrelated jobs.
    pub allow_full_release: bool,
}

impl Default for RestrictedReoptConfig {
    fn default() -> Self {
        Self {
            time_limit: 30.0, max_attempts: 6,
            initial_max_changes: 2, max_changes: 32, max_radius_attempts: 5,
            initial_max_blocks: 8, max_blocks: 256,
            initial_max_free_variables: 256, max_free_variables: 8192,
            initial_node_limit: 256, max_node_limit: 8192,
            initial_attempt_seconds: 0.5, max_attempt_seconds: 8.0,
            max_blocker_depth: 4, max_escape_moves: 3, max_blockers_per_row: 3,
            planning_work_limit: 4_000_000,
            max_witnesses_per_block: 2, max_path_rows: 4096,
            diversify_ties: true, allow_full_release: true,
        }
    }
}

impl RestrictedReoptConfig {
    pub(crate) fn validate(self) -> Result<()> {
        ensure!(self.time_limit.is_finite() && self.time_limit >= 0.0,
            "Re-optimization time limit must be finite and nonnegative");
        ensure!(self.initial_max_changes > 0 && self.initial_max_changes <= self.max_changes
            && self.max_radius_attempts > 0, "Invalid semantic radius limits");
        ensure!(self.initial_max_blocks > 0 && self.initial_max_blocks <= self.max_blocks,
            "Invalid re-optimization block caps");
        ensure!(self.initial_max_free_variables > 0
            && self.initial_max_free_variables <= self.max_free_variables,
            "Invalid re-optimization variable caps");
        ensure!(self.initial_node_limit > 0 && self.initial_node_limit <= self.max_node_limit,
            "Invalid re-optimization node caps");
        ensure!(self.initial_attempt_seconds.is_finite() && self.initial_attempt_seconds > 0.0
            && self.max_attempt_seconds.is_finite()
            && self.max_attempt_seconds >= self.initial_attempt_seconds,
            "Invalid re-optimization per-attempt time limits");
        ensure!(self.max_escape_moves > 0 && self.max_blockers_per_row > 0
            && self.planning_work_limit > 0, "Invalid blocker-planning limits");
        ensure!((1..=8).contains(&self.max_witnesses_per_block) && self.max_path_rows > 0
            && self.max_escape_moves <= 16 && self.max_blockers_per_row <= 24,
            "Invalid witness limits");
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RestrictedReoptTermination {
    AlreadyFeasible, Feasible, TimeLimit, AttemptLimit, NoMovableBlocks,
    NeighborhoodLimit, NeighborhoodInfeasible, SearchFailure, FinalValidationFailed,
}
impl RestrictedReoptTermination {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AlreadyFeasible => "already_feasible", Self::Feasible => "feasible",
            Self::TimeLimit => "time_limit", Self::AttemptLimit => "attempt_limit",
            Self::NoMovableBlocks => "no_movable_blocks",
            Self::NeighborhoodLimit => "neighborhood_limit",
            Self::NeighborhoodInfeasible => "neighborhood_infeasible",
            Self::SearchFailure => "search_failure",
            Self::FinalValidationFailed => "final_validation_failed",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum DecisionBlock { Job(i64), Choice(usize), Binary(u64) }
impl DecisionBlock {
    fn to_json(self) -> Value {
        match self {
            Self::Job(id) => json!({"kind": "job", "job": id}),
            Self::Choice(row) => json!({"kind": "choice_group", "row_index": row}),
            Self::Binary(id) => json!({"kind": "binary", "variable_id": id}),
        }
    }
}

#[derive(Debug)]
pub struct AttemptDiagnostics {
    pub attempt: usize,
    pub neighborhood_attempt: usize,
    pub radius_attempt: usize,
    pub max_changes: usize,
    pub unavoidable_changes: usize,
    pub actual_changes: Option<usize>,
    pub block_cap: usize,
    pub variable_cap: usize,
    pub node_limit: u64,
    pub search_seconds: f64,
    pub stage_budget_seconds: f64,
    /// Phase timings are charged only on the attempt that performs the work.
    pub planning_seconds: f64,
    pub neighborhood_preparation_seconds: f64,
    pub radius_setup_seconds: f64,
    pub search_elapsed_seconds: f64,
    pub core_blocks: usize,
    pub directed_expansion_blocks: usize,
    pub escape_moves_evaluated: u64,
    pub blocking_rows_examined: u64,
    pub planning_work: u64,
    pub planning_truncated: bool,
    pub max_witness_path_rows: usize,
    pub witnesses_pruned: u64,
    pub equality_direction_flips: u64,
    pub residual_lp: Option<ResidualLpSize>,
    pub residual_build_seconds: f64,
    pub blocks: Vec<DecisionBlock>,
    pub free_variables: usize,
    pub fixed_variables: usize,
    pub uncovered_constraint_ids: Vec<u64>,
    /// All movable blocks are candidates; a binding radius may still restrict them.
    pub full_release: bool,
    pub termination: String,
    pub nodes: u64,
    pub lp_solves: u64,
    pub semantic_branches: u64,
    pub pruned_radius: u64,
    pub radius_keep_fixings: u64,
    pub elapsed_seconds: f64,
    pub message: Option<String>,
}
impl AttemptDiagnostics {
    pub fn to_json(&self) -> Value {
        json!({
            "attempt": self.attempt, "block_cap": self.block_cap,
            "neighborhood_attempt": self.neighborhood_attempt,
            "radius_attempt": self.radius_attempt, "max_changes": self.max_changes,
            "unavoidable_changes": self.unavoidable_changes, "actual_changes": self.actual_changes,
            "distance_unit": "changed_decision_blocks",
            "radius_binding": self.max_changes < self.blocks.len(),
            "candidate_blocks": self.blocks.len(),
            "candidate_jobs": self.blocks.iter().filter(|b| matches!(b, DecisionBlock::Job(_))).count(),
            "infeasibility_scope": "candidate_neighborhood_and_change_radius",
            "variable_cap": self.variable_cap, "node_limit": self.node_limit,
            "search_seconds": self.search_seconds, "core_blocks": self.core_blocks,
            "search_budget_scope": "tree_search_only",
            "stage_budget_seconds": self.stage_budget_seconds,
            "planning_seconds": self.planning_seconds,
            "neighborhood_preparation_seconds": self.neighborhood_preparation_seconds,
            "radius_setup_seconds": self.radius_setup_seconds,
            "search_elapsed_seconds": self.search_elapsed_seconds,
            "directed_expansion_blocks": self.directed_expansion_blocks,
            "escape_moves_evaluated": self.escape_moves_evaluated,
            "blocking_rows_examined": self.blocking_rows_examined,
            "planning_work": self.planning_work, "planning_truncated": self.planning_truncated,
            "max_witness_path_rows": self.max_witness_path_rows,
            "witnesses_pruned": self.witnesses_pruned,
            "equality_direction_flips": self.equality_direction_flips,
            "residual_lp": self.residual_lp.map(|d| json!({
                "columns": d.columns, "rows": d.rows, "nonzeros": d.nonzeros,
                "fixed_columns": d.fixed_columns, "constant_rows_removed": d.constant_rows_removed,
                "constant_infeasible": d.constant_infeasible,
                "indexed_build": d.indexed_build, "source_rows_visited": d.source_rows_visited,
            })),
            "residual_build_seconds": self.residual_build_seconds,
            "blocks": self.blocks.iter().map(|b| b.to_json()).collect::<Vec<_>>(),
            "free_variables": self.free_variables, "fixed_variables": self.fixed_variables,
            "uncovered_constraint_ids": self.uncovered_constraint_ids,
            "full_release": self.full_release, "termination": self.termination,
            "nodes": self.nodes, "lp_solves": self.lp_solves,
            "semantic_branches": self.semantic_branches, "pruned_radius": self.pruned_radius,
            "radius_keep_fixings": self.radius_keep_fixings,
            "elapsed_seconds": self.elapsed_seconds, "message": self.message,
        })
    }
}

#[derive(Debug)]
pub struct RestrictedReoptDiagnostics {
    pub termination: RestrictedReoptTermination,
    pub initial_violated_constraint_ids: Vec<u64>,
    pub attempts: Vec<AttemptDiagnostics>,
    pub final_feasible: bool,
    pub objective: Option<f64>,
    pub elapsed_seconds: f64,
    pub seed: u64,
    pub preparation_seconds: f64,
    pub workspace_setup_seconds: f64,
    pub planning_seconds: f64,
    pub search_elapsed_seconds: f64,
    pub validation_seconds: f64,
    pub message: Option<String>,
}
impl RestrictedReoptDiagnostics {
    pub fn to_json(&self) -> Value {
        json!({
            "termination": self.termination.as_str(), "seed": self.seed,
            "initial_violated_rows": self.initial_violated_constraint_ids.len(),
            "initial_violated_constraint_ids": self.initial_violated_constraint_ids,
            "attempts": self.attempts.iter().map(AttemptDiagnostics::to_json).collect::<Vec<_>>(),
            "attempt_count": self.attempts.len(), "final_feasible": self.final_feasible,
            "objective": self.objective, "elapsed_seconds": self.elapsed_seconds,
            "preparation_seconds": self.preparation_seconds,
            "workspace_setup_seconds": self.workspace_setup_seconds,
            "planning_seconds": self.planning_seconds, "search_elapsed_seconds": self.search_elapsed_seconds,
            "validation_seconds": self.validation_seconds, "message": self.message,
            "budget_policy": "shared_setup_then_stage_setup_then_radius_tree_slices",
            "local_nodes": self.attempts.iter().map(|a| a.nodes).sum::<u64>(),
            "local_lp_solves": self.attempts.iter().map(|a| a.lp_solves).sum::<u64>(),
            "bound_scope": "restricted_neighborhood", "global_bound_exported": false,
            "strategy": "surgical_centered_restricted_feasibility",
            "neighborhood_selection": "escape_moves_and_blockers",
            "lp_model": "compact_residual",
            "distance_unit": "changed_decision_blocks",
            "feasibility_tolerance": FEASIBILITY_TOL,
        })
    }
}

#[derive(Debug)]
pub struct RestrictedReoptResult {
    pub incumbent: Option<State>,
    pub diagnostics: RestrictedReoptDiagnostics,
}
impl RestrictedReoptResult {
    pub fn feasible_incumbent(&self) -> Option<&State> { self.incumbent.as_ref() }
}

#[derive(Debug)]
enum Domain { OneOf(Vec<u64>), Binary(Vec<u8>) }
#[derive(Debug, Clone, Copy)]
struct Effect { row: usize, lower_delta: f64, upper_delta: f64 }
#[derive(Debug)]
struct Block {
    key: DecisionBlock,
    variables: Vec<u64>,
    domain: Domain,
    free_count: usize,
    effects: Vec<Effect>,
    /// Actual seed contribution, including rows invariant across this block's
    /// choices. Needed to evaluate a whole relocation without phantom effects.
    current_effects: Vec<(usize, f64)>,
}

/// Cached sparse block activity intervals. Exactly-one domains are evaluated as
/// a choice of coefficients, not as independent binaries; absent coefficients = 0.
fn make_block(
    key: DecisionBlock, variables: Vec<u64>, domain: Domain,
    lifted: &LiftedModel<'_>, state: &State,
    deadline: Deadline,
) -> Result<Option<Block>> {
    deadline.check()?;
    let mut work = 0;
    let (free_count, differs) = match &domain {
        Domain::OneOf(ids) => {
            ensure!(!ids.is_empty(), "Empty effective domain for {key:?}");
            let mut differs = ids.len() > 1;
            if !differs {
                for id in &variables {
                    deadline.poll(&mut work)?;
                    if state.entries[id] != if *id == ids[0] { 1.0 } else { 0.0 } { differs = true; break; }
                }
            }
            (if ids.len() > 1 { ids.len() } else { 0 }, differs)
        }
        Domain::Binary(values) => {
            ensure!(!values.is_empty(), "Empty binary domain for {key:?}");
            (usize::from(values.len() > 1), values.len() > 1
                || state.entries[&variables[0]] != f64::from(values[0]))
        }
    };
    if !differs { return Ok(None); }
    let available_ids = match &domain { Domain::OneOf(ids) => ids, Domain::Binary(_) => &variables };
    let mut available = BTreeSet::new();
    for &id in available_ids { deadline.poll(&mut work)?; available.insert(id); }
    // row -> (current activity, minimum available coefficient, maximum, count).
    let mut entries = BTreeMap::<usize, (f64, f64, f64, usize)>::new();
    for &id in &variables {
        deadline.poll(&mut work)?;
        let effects = lifted.candidate_effects(id).context("Missing block effects")?;
        for e in &effects.row_effects {
            deadline.poll(&mut work)?;
            let entry = entries.entry(e.row_index).or_insert((0.0, f64::INFINITY, f64::NEG_INFINITY, 0));
            entry.0 += e.coefficient * state.entries[&id];
            if available.contains(&id) {
                entry.1 = entry.1.min(e.coefficient);
                entry.2 = entry.2.max(e.coefficient);
                entry.3 += 1;
            }
        }
    }
    let mut effects = Vec::with_capacity(entries.len());
    let mut current_effects = Vec::new();
    for (row, (current, mut lo, mut hi, count)) in entries {
        deadline.poll(&mut work)?;
        if current != 0.0 { current_effects.push((row, current)); }
        match &domain {
            Domain::OneOf(ids) => {
                if count < ids.len() { lo = lo.min(0.0); hi = hi.max(0.0); }
            }
            Domain::Binary(values) => {
                let coefficient = lo;
                lo = values.iter().map(|&x| coefficient * f64::from(x)).fold(f64::INFINITY, f64::min);
                hi = values.iter().map(|&x| coefficient * f64::from(x)).fold(f64::NEG_INFINITY, f64::max);
            }
        }
        ensure!(current.is_finite() && lo.is_finite() && hi.is_finite(), "Block activity overflow");
        let lower_delta = lo - current;
        let upper_delta = hi - current;
        ensure!(lower_delta.is_finite() && upper_delta.is_finite(), "Block interval overflow");
        if lower_delta != 0.0 || upper_delta != 0.0 {
            effects.push(Effect { row, lower_delta, upper_delta });
        }
    }
    deadline.check()?;
    Ok(Some(Block { key, variables, domain, free_count, effects, current_effects }))
}

struct Problem<'a, 'b> {
    lifted: &'a LiftedModel<'b>,
    blocks: Vec<Block>,
    row_blocks: Vec<Vec<usize>>,
    activities: Vec<f64>,
    scales: Vec<f64>,
    objective_costs: BTreeMap<u64, f64>,
    violated_rows: Vec<usize>,
}

impl<'a, 'b> Problem<'a, 'b> {
    #[cfg(test)]
    fn build(instance: &Instance, lifted: &'a LiftedModel<'b>, state: &State) -> Result<Self> {
        Self::build_with_deadline(instance, lifted, state, Deadline::unlimited())
    }

    fn build_with_deadline(
        instance: &Instance, lifted: &'a LiftedModel<'b>, state: &State, deadline: Deadline,
    ) -> Result<Self> {
        deadline.check()?;
        let mut work = 0;
        let mut job_for_group = BTreeMap::new();
        for (&job, choice) in lifted.jobs() {
            deadline.poll(&mut work)?;
            job_for_group.insert(choice.choice_group_id(), job);
        }
        // Ordered insertion avoids a non-interruptible full block sort.
        let mut ordered_blocks = BTreeMap::new();
        let mut owned = BTreeSet::new();
        for (&group_id, group) in lifted.choice_groups() {
            deadline.check()?;
            let (key, available) = if let Some(&job) = job_for_group.get(&group_id) {
                let domain = lifted.job_domain(job).context("Missing job domain")?;
                let mut available = Vec::new();
                for start in &domain.effective_available {
                    deadline.poll(&mut work)?; available.push(start.variable_id);
                }
                (DecisionBlock::Job(job), available)
            } else {
                let mut available = Vec::new();
                for &id in &group.available_variable_ids {
                    deadline.poll(&mut work)?;
                    if !lifted.is_forbidden_start(id) { available.push(id); }
                }
                (DecisionBlock::Choice(group_id), available)
            };
            for &id in &group.variable_ids {
                deadline.poll(&mut work)?;
                ensure!(owned.insert(id), "Overlapping choice ownership in re-optimization");
            }
            if let Some(block) = make_block(key, group.variable_ids.clone(), Domain::OneOf(available), lifted, state, deadline)? {
                ordered_blocks.insert(key, block);
            }
        }
        for (id, variable) in instance.decision_variables() {
            deadline.poll(&mut work)?;
            ensure!(variable.kind() == Kind::Binary && variable.substituted_value().is_none(),
                "Re-optimization requires unsubstituted binary variables");
            let id = id.into_inner();
            if owned.contains(&id) { continue; }
            let values: Vec<u8> = [0_u8, 1].into_iter().filter(|&value| {
                let x = f64::from(value);
                x >= variable.bound().lower() && x <= variable.bound().upper()
                    && (value == 0 || !lifted.is_forbidden_start(id))
            }).collect();
            if let Some(block) = make_block(DecisionBlock::Binary(id), vec![id], Domain::Binary(values), lifted, state, deadline)? {
                ordered_blocks.insert(block.key, block);
            }
        }
        let mut blocks = Vec::with_capacity(ordered_blocks.len());
        for block in ordered_blocks.into_values() { deadline.poll(&mut work)?; blocks.push(block); }
        let rows = &lifted.structure().rows;
        let mut activities = Vec::with_capacity(rows.len());
        let mut scales = Vec::with_capacity(rows.len());
        let mut violated_rows = Vec::new();
        // One cancellable seed pass; later residuals reuse these activities.
        for (r, row) in rows.iter().enumerate() {
            deadline.poll(&mut work)?;
            let mut activity = 0.0;
            let mut scale = row.rhs.abs();
            for &(id, a) in &row.terms {
                deadline.poll(&mut work)?;
                activity += state.entries[&id] * a; scale = scale.max(a.abs());
            }
            ensure!(activity.is_finite(), "Re-optimization row activity overflow");
            if activity > row.rhs + FEASIBILITY_TOL
                || (row.equality == Equality::EqualToZero && activity < row.rhs - FEASIBILITY_TOL) {
                violated_rows.push(r);
            }
            activities.push(activity); scales.push(scale.max(1e-12));
        }
        let mut objective_costs = BTreeMap::new();
        for (id, coefficient) in instance.objective().linear_terms() {
            deadline.poll(&mut work)?;
            objective_costs.insert(id.into_inner(), coefficient.into_inner());
        }
        let mut row_blocks = vec![Vec::new(); rows.len()];
        for (b, block) in blocks.iter().enumerate() {
            for e in &block.effects { deadline.poll(&mut work)?; row_blocks[e.row].push(b); }
        }
        deadline.check()?;
        Ok(Self { lifted, blocks, row_blocks, activities, scales, objective_costs, violated_rows })
    }

    #[cfg(test)]
    fn fixings(&self, state: &State, selected: &BTreeSet<usize>) -> Bounds {
        self.fixings_checked(state, selected, Deadline::unlimited()).expect("Unlimited preparation")
    }

    fn fixings_checked(&self, state: &State, selected: &BTreeSet<usize>, deadline: Deadline) -> Result<Bounds> {
        deadline.check()?;
        let mut work = 0;
        let mut fixings = Bounds::with_capacity(state.entries.len());
        for (&id, &v) in &state.entries { deadline.poll(&mut work)?; fixings.insert(id, (v, v)); }
        for &b in selected {
            deadline.check()?;
            let block = &self.blocks[b];
            match &block.domain {
                Domain::OneOf(ids) => {
                    // Excluded options stay at zero, even for an inconsistent seed.
                    for &id in &block.variables { deadline.poll(&mut work)?; fixings.insert(id, (0.0, 0.0)); }
                    if ids.len() == 1 { fixings.insert(ids[0], (1.0, 1.0)); }
                    else { for id in ids { deadline.poll(&mut work)?; fixings.remove(id); } }
                }
                Domain::Binary(values) => {
                    let id = block.variables[0];
                    if values.len() == 1 {
                        let value = f64::from(values[0]); fixings.insert(id, (value, value));
                    } else { fixings.remove(&id); }
                }
            }
        }
        deadline.check()?;
        Ok(fixings)
    }

    fn release_columns(
        &self, state: &State, selected: &BTreeSet<usize>, fixings: &Bounds, deadline: Deadline,
    ) -> Result<(BTreeSet<u64>, BTreeMap<u64, f64>)> {
        let mut free = BTreeSet::new();
        let mut changed_fixed = BTreeMap::new();
        let mut work = 0;
        for &b in selected {
            for &id in &self.blocks[b].variables {
                deadline.poll(&mut work)?;
                if let Some(&(value, _)) = fixings.get(&id) {
                    if value != state.entries[&id] { changed_fixed.insert(id, value); }
                } else { free.insert(id); }
            }
        }
        deadline.check()?;
        Ok((free, changed_fixed))
    }

    fn center(&self, state: &State, selected: &BTreeSet<usize>, max_changes: usize)
        -> CenteredNeighborhood
    {
        let mut keep_values = Vec::with_capacity(selected.len());
        let mut unavoidable_changes = 0;
        for &b in selected {
            let block = &self.blocks[b];
            match &block.domain {
                Domain::OneOf(_) => {
                    let chosen: Vec<_> = block.variables.iter().copied()
                        .filter(|id| state.entries[id] == 1.0).collect();
                    if chosen.len() == 1 {
                        // A forbidden repaired start still has a KEEP literal;
                        // root fixings force CHANGE and consume one radius unit.
                        keep_values.push((chosen[0], 1));
                    } else {
                        // No feasible exactly-one choice can equal this block.
                        unavoidable_changes += 1;
                    }
                }
                Domain::Binary(_) => {
                    let id = block.variables[0];
                    keep_values.push((id, u8::from(state.entries[&id] == 1.0)));
                }
            }
        }
        CenteredNeighborhood { keep_values, unavoidable_changes, max_changes }
    }

    fn changed_blocks(&self, seed: &State, candidate: &State, selected: &BTreeSet<usize>) -> usize {
        selected.iter().filter(|&&b| self.blocks[b].variables.iter()
            .any(|id| seed.entries.get(id) != candidate.entries.get(id))).count()
    }
}

fn change_radii(config: RestrictedReoptConfig, blocks: usize) -> Vec<usize> {
    let cap = config.max_changes.min(blocks);
    let mut radius = config.initial_max_changes.min(cap);
    let mut radii = Vec::new();
    for _ in 0..config.max_radius_attempts {
        radii.push(radius);
        if radius == cap { break; }
        radius = radius.saturating_mul(2).min(cap);
    }
    radii
}

fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
fn tie_key(block: usize, attempt: usize, seed: u64, diversify: bool) -> (u64, usize) {
    let rank = if attempt > 0 && diversify {
        mix(seed ^ (attempt as u64).wrapping_mul(0x9e3779b97f4a7c15) ^ block as u64)
    } else { block as u64 };
    (rank, block)
}
fn grown_usize(initial: usize, cap: usize, attempt: usize) -> usize {
    (0..attempt).fold(initial, |v, _| v.saturating_mul(2).min(cap)).min(cap)
}
fn grown_u64(initial: u64, cap: u64, attempt: usize) -> u64 {
    (0..attempt).fold(initial, |v, _| v.saturating_mul(2).min(cap)).min(cap)
}
fn grown_seconds(config: RestrictedReoptConfig, attempt: usize) -> f64 {
    (0..attempt).fold(config.initial_attempt_seconds,
        |v, _| (v * 2.0).min(config.max_attempt_seconds))
}

#[path = "reopt_neighborhood.rs"]
mod neighborhood;
use neighborhood::plan_with_deadline;
#[cfg(test)]
use neighborhood::plan;

/// Preparation and tree search are distinct operations. In particular, the
/// backend cannot hide a full residual rebuild inside a tiny radius slice.
trait ReoptBackend {
    fn initialize(&mut self, deadline: Deadline) -> Result<()> { deadline.check() }
    fn prepare_neighborhood(
        &mut self, _fixings: &Bounds, _seed: &ResidualSeed<'_, '_>, _epoch: usize, deadline: Deadline,
    ) -> Result<Option<ResidualLpSize>> { deadline.check()?; Ok(None) }
    fn prepare_radius(
        &mut self, _center: &CenteredNeighborhood, _epoch: usize, deadline: Deadline,
    ) -> Result<()> { deadline.check() }
    fn search(
        &mut self, options: Options, fixings: &Bounds, center: &CenteredNeighborhood,
        epoch: usize, deadline: Deadline,
    ) -> Result<SearchReport>;
}

struct ExactReoptBackend<'a> {
    instance: &'a Instance,
    workspace: Option<bnb::RestrictedSearch<'a>>,
}
impl ReoptBackend for ExactReoptBackend<'_> {
    fn initialize(&mut self, deadline: Deadline) -> Result<()> {
        self.workspace = Some(bnb::RestrictedSearch::new_with_deadline(self.instance, deadline)?);
        Ok(())
    }
    fn prepare_neighborhood(
        &mut self, fixings: &Bounds, seed: &ResidualSeed<'_, '_>, epoch: usize, deadline: Deadline,
    ) -> Result<Option<ResidualLpSize>> {
        self.workspace.as_mut().context("Reopt workspace not initialized")?
            .prepare_indexed(fixings, seed, epoch, deadline).map(Some)
    }
    fn prepare_radius(
        &mut self, center: &CenteredNeighborhood, epoch: usize, deadline: Deadline,
    ) -> Result<()> {
        self.workspace.as_mut().context("Reopt workspace not initialized")?
            .prepare_radius(center, epoch, deadline)
    }
    fn search(
        &mut self, options: Options, fixings: &Bounds, center: &CenteredNeighborhood,
        epoch: usize, deadline: Deadline,
    ) -> Result<SearchReport> {
        self.workspace.as_mut().context("Reopt workspace not initialized")?
            .solve_prepared_centered(options, fixings, center, epoch, deadline)
    }
}

/// Compatibility entry point for the constructive/repair pipeline. Assignment
/// values, not selected-job or row-activity caches, determine the neighborhood.
pub fn reoptimize(
    instance: &Instance, lifted: &LiftedModel<'_>, state: &HeuristicState,
    config: RestrictedReoptConfig, seed: u64,
) -> Result<RestrictedReoptResult> {
    reoptimize_assignment(instance, lifted, state.assignment(), config, seed)
}

/// Also useful when a caller already has a complete binary assignment.
/// The infeasible exterior is NEVER installed as a B&B incumbent.
pub fn reoptimize_assignment(
    instance: &Instance, lifted: &LiftedModel<'_>, state: &State,
    config: RestrictedReoptConfig, seed: u64,
) -> Result<RestrictedReoptResult> {
    reoptimize_with_backend(instance, lifted, state, config, seed,
        ExactReoptBackend { instance, workspace: None })
}

// Preserve the existing two-argument injection seam without editing test files.
// Injected backends still undergo exterior, radius and original-model validation.
#[cfg(test)]
struct InjectedSearch<F>(F);
#[cfg(test)]
impl<F: FnMut(Options, &Bounds) -> Result<SearchReport>> ReoptBackend for InjectedSearch<F> {
    fn search(
        &mut self, options: Options, fixings: &Bounds, _center: &CenteredNeighborhood,
        _epoch: usize, _deadline: Deadline,
    ) -> Result<SearchReport> { (self.0)(options, fixings) }
}

#[cfg(test)]
fn reoptimize_with_search<F>(
    instance: &Instance, lifted: &LiftedModel<'_>, state: &State,
    config: RestrictedReoptConfig, seed: u64, search: F,
) -> Result<RestrictedReoptResult>
where F: FnMut(Options, &Bounds) -> Result<SearchReport> {
    reoptimize_with_backend(instance, lifted, state, config, seed, InjectedSearch(search))
}

fn reoptimize_with_backend<B: ReoptBackend>(
    instance: &Instance, lifted: &LiftedModel<'_>, state: &State,
    config: RestrictedReoptConfig, seed: u64, mut backend: B,
) -> Result<RestrictedReoptResult> {
    let start = Instant::now();
    config.validate()?;
    bnb::validate_binary_assignment(instance, state)?;
    let checked = instance.evaluate(state, ATol::new(FEASIBILITY_TOL)?)?;
    ensure!(checked.objective().is_finite(), "Non-finite seed objective");
    let mut diagnostics = RestrictedReoptDiagnostics {
        termination: RestrictedReoptTermination::AttemptLimit,
        initial_violated_constraint_ids: Vec::new(), attempts: Vec::new(),
        final_feasible: false, objective: None, elapsed_seconds: 0.0, seed, preparation_seconds: 0.0,
        workspace_setup_seconds: 0.0, planning_seconds: 0.0, search_elapsed_seconds: 0.0,
        validation_seconds: start.elapsed().as_secs_f64(), message: None,
    };
    if checked.feasible() {
        diagnostics.termination = RestrictedReoptTermination::AlreadyFeasible;
        diagnostics.final_feasible = true; diagnostics.objective = Some(*checked.objective());
        diagnostics.elapsed_seconds = start.elapsed().as_secs_f64();
        return Ok(RestrictedReoptResult { incumbent: Some(state.clone()), diagnostics });
    }
    if config.time_limit == 0.0 || config.max_attempts == 0 {
        diagnostics.termination = if config.time_limit == 0.0 {
            RestrictedReoptTermination::TimeLimit
        } else { RestrictedReoptTermination::AttemptLimit };
        diagnostics.elapsed_seconds = start.elapsed().as_secs_f64();
        return Ok(RestrictedReoptResult { incumbent: None, diagnostics });
    }
    let deadline = Deadline::new(start, config.time_limit);
    let preparation_start = Instant::now();
    let prepared = Problem::build_with_deadline(instance, lifted, state, deadline);
    diagnostics.preparation_seconds = preparation_start.elapsed().as_secs_f64();
    let problem = match prepared {
        Ok(problem) => problem,
        Err(error) if timed_out(&error) => {
            diagnostics.termination = RestrictedReoptTermination::TimeLimit;
            diagnostics.message = Some("Time limit during shared reopt context preparation".into());
            diagnostics.elapsed_seconds = start.elapsed().as_secs_f64();
            return Ok(RestrictedReoptResult { incumbent: None, diagnostics });
        }
        Err(error) => return Err(error),
    };
    diagnostics.initial_violated_constraint_ids = problem.violated_rows.iter()
        .map(|&r| lifted.structure().rows[r].constraint_id).collect();
    // No row cache mismatch can silently become a successful heuristic result.
    ensure!(!diagnostics.initial_violated_constraint_ids.is_empty(),
        "Original model and lifted rows disagree on seed feasibility");
    if problem.blocks.is_empty() {
        diagnostics.termination = RestrictedReoptTermination::NoMovableBlocks;
    } else {
        // Validate/create the reusable workspace once, before any width or
        // radius slice. A timeout here is terminal, not retried at every radius.
        let setup_start = Instant::now();
        let initialized = backend.initialize(deadline);
        diagnostics.workspace_setup_seconds = setup_start.elapsed().as_secs_f64();
        diagnostics.preparation_seconds += diagnostics.workspace_setup_seconds;
        if let Err(error) = initialized {
            diagnostics.termination = if timed_out(&error) { RestrictedReoptTermination::TimeLimit }
                else { RestrictedReoptTermination::SearchFailure };
            diagnostics.message = Some(format!("Shared workspace preparation: {error:#}"));
            diagnostics.elapsed_seconds = start.elapsed().as_secs_f64();
            return Ok(RestrictedReoptResult { incumbent: None, diagnostics });
        }
    }
    // For a fixed candidate set, infeasibility at K also covers smaller K,
    // but says nothing about larger radii. The repaired center is fixed throughout.
    let mut proven_infeasible = BTreeMap::<Vec<usize>, usize>::new();
    let mut incumbent = None;
    'neighborhoods: for neighborhood_attempt in 0..config.max_attempts {
        if problem.blocks.is_empty() { break; }
        if start.elapsed().as_secs_f64() >= config.time_limit {
            diagnostics.termination = RestrictedReoptTermination::TimeLimit; break;
        }
        let stage_deadline = deadline.capped(grown_seconds(config, neighborhood_attempt));
        let stage_budget = stage_deadline.remaining();
        let planning_start = Instant::now();
        let plan = plan_with_deadline(&problem, config, neighborhood_attempt, seed, stage_deadline)?;
        let planning_seconds = planning_start.elapsed().as_secs_f64();
        diagnostics.planning_seconds += planning_seconds;
        let signature: Vec<_> = plan.selected.iter().copied().collect();
        let full_release = plan.selected.len() == problem.blocks.len();
        let node_limit = grown_u64(config.initial_node_limit, config.max_node_limit, neighborhood_attempt);
        // Build the exterior only if this width reaches an actual search. Keep
        // it unchanged across radii, along with its explicit cache epoch.
        let mut exterior = None;
        let mut residual_size = None;
        let radii = change_radii(config, plan.selected.len());
        let unrestricted_radius = *radii.last().unwrap();
        let mut jump_to_unrestricted = false;
        for (radius_attempt, &max_changes) in radii.iter().enumerate() {
            if jump_to_unrestricted && max_changes != unrestricted_radius {
                continue;
            }
            let attempt_start = if radius_attempt == 0 { planning_start } else { Instant::now() };
            let center = problem.center(state, &plan.selected, max_changes);
            let mut detail = AttemptDiagnostics {
                attempt: diagnostics.attempts.len(), neighborhood_attempt, radius_attempt,
                max_changes, unavoidable_changes: center.unavoidable_changes, actual_changes: None,
                block_cap: grown_usize(config.initial_max_blocks, config.max_blocks, neighborhood_attempt),
                variable_cap: grown_usize(config.initial_max_free_variables, config.max_free_variables, neighborhood_attempt),
                node_limit, search_seconds: 0.0, core_blocks: plan.core_blocks,
                stage_budget_seconds: stage_budget,
                planning_seconds: if radius_attempt == 0 { planning_seconds } else { 0.0 },
                neighborhood_preparation_seconds: 0.0, radius_setup_seconds: 0.0,
                search_elapsed_seconds: 0.0,
                blocks: signature.iter().map(|&b| problem.blocks[b].key).collect(),
                free_variables: plan.free_variables,
                fixed_variables: instance.decision_variables().len() - plan.free_variables,
                directed_expansion_blocks: plan.stats.directed_expansion_blocks,
                escape_moves_evaluated: plan.stats.escape_moves_evaluated,
                blocking_rows_examined: plan.stats.blocking_rows_examined,
                planning_work: plan.stats.work,
                planning_truncated: plan.stats.truncated,
                max_witness_path_rows: plan.stats.max_witness_path_rows,
                witnesses_pruned: plan.stats.witnesses_pruned,
                equality_direction_flips: plan.stats.equality_direction_flips,
                residual_lp: residual_size, residual_build_seconds: 0.0,
                uncovered_constraint_ids: plan.uncovered.clone(), full_release,
                termination: String::new(), nodes: 0, lp_solves: 0,
                semantic_branches: 0, pruned_radius: 0, radius_keep_fixings: 0,
                elapsed_seconds: attempt_start.elapsed().as_secs_f64(), message: None,
            };
            if plan.timed_out {
                detail.termination = "planning_time_limit".into(); diagnostics.attempts.push(detail);
                if deadline.remaining() <= 0.0 {
                    diagnostics.termination = RestrictedReoptTermination::TimeLimit; break 'neighborhoods;
                }
                diagnostics.termination = RestrictedReoptTermination::AttemptLimit; break;
            }
            if !detail.uncovered_constraint_ids.is_empty() {
                // An interrupted interval update is not a completed coverage
                // certificate. Neither case is a global infeasibility claim.
                detail.termination = if plan.stats.truncated { "planning_work_limit" }
                    else { "insufficient_row_coverage" }.into();
                diagnostics.attempts.push(detail);
                diagnostics.termination = RestrictedReoptTermination::NeighborhoodLimit; break;
            }
            if proven_infeasible.get(&signature).is_some_and(|&proven_radius| max_changes <= proven_radius) {
                detail.termination = "duplicate_proven_infeasible".into(); diagnostics.attempts.push(detail);
                diagnostics.termination = RestrictedReoptTermination::NeighborhoodInfeasible; continue;
            }
            if exterior.is_none() {
                let preparation_start = Instant::now();
                let prepared = (|| {
                    let fixings = problem.fixings_checked(state, &plan.selected, stage_deadline)?;
                    let (free_ids, changed_fixed) = problem.release_columns(state, &plan.selected, &fixings, stage_deadline)?;
                    let residual_seed = ResidualSeed { lifted, state, activities: &problem.activities,
                        violated_rows: &problem.violated_rows, objective: *checked.objective(),
                        costs: &problem.objective_costs, free_ids: &free_ids, changed_fixed: &changed_fixed };
                    let residual_start = Instant::now();
                    let result = backend.prepare_neighborhood(&fixings, &residual_seed, neighborhood_attempt, stage_deadline);
                    detail.residual_build_seconds = residual_start.elapsed().as_secs_f64();
                    residual_size = result?;
                    detail.residual_lp = residual_size;
                    Ok((fixings, free_ids, changed_fixed))
                })();
                detail.neighborhood_preparation_seconds = preparation_start.elapsed().as_secs_f64();
                diagnostics.preparation_seconds += detail.neighborhood_preparation_seconds;
                match prepared {
                    Ok(prepared) => exterior = Some(prepared),
                    Err(error) if timed_out(&error) => {
                        detail.termination = "neighborhood_preparation_time_limit".into(); detail.message = Some(error.to_string());
                        detail.elapsed_seconds = attempt_start.elapsed().as_secs_f64(); diagnostics.attempts.push(detail);
                        diagnostics.termination = RestrictedReoptTermination::AttemptLimit; break;
                    }
                    Err(error) => {
                        detail.termination = "preparation_error".into(); detail.message = Some(format!("{error:#}"));
                        detail.elapsed_seconds = attempt_start.elapsed().as_secs_f64(); diagnostics.attempts.push(detail);
                        diagnostics.termination = RestrictedReoptTermination::SearchFailure; break 'neighborhoods;
                    }
                }
            }
            let (fixings, _, _) = exterior.as_ref().unwrap();
            let radius_start = Instant::now();
            let prepared = backend.prepare_radius(&center, neighborhood_attempt, stage_deadline);
            detail.radius_setup_seconds = radius_start.elapsed().as_secs_f64();
            diagnostics.preparation_seconds += detail.radius_setup_seconds;
            if let Err(error) = prepared {
                let timeout = timed_out(&error);
                detail.termination = if timeout { "radius_preparation_time_limit" } else { "preparation_error" }.into();
                detail.message = Some(format!("{error:#}"));
                detail.elapsed_seconds = attempt_start.elapsed().as_secs_f64(); diagnostics.attempts.push(detail);
                diagnostics.termination = if timeout { RestrictedReoptTermination::AttemptLimit }
                    else { RestrictedReoptTermination::SearchFailure };
                if timeout { break; } else { break 'neighborhoods; }
            }
            // Only now allocate a radius slice. All setup has been paid from
            // the parent stage, once, and cannot consume or restart this slice.
            let remaining = deadline.remaining();
            let stage_remaining = stage_deadline.remaining();
            let radii_left = radii.len() - radius_attempt;
            let fair_share = stage_remaining / radii_left as f64;

            let radius_binding = max_changes < unrestricted_radius;

            let requested_seconds = if !radius_binding {
                // Final/unrestricted radius gets everything left in this width stage.
                stage_remaining
            } else {
                // Binding radii are probes, not places to spend the stage.
                fair_share.min(2.0)
            };
            detail.search_seconds = requested_seconds
            .min(stage_remaining)
            .min(remaining);

            // On the final candidate-width stage, use the budget policy learned from
            // medium_02: give K=16 a short chance, then reserve real time for K=32.
            let final_width_stage = neighborhood_attempt + 1 == config.max_attempts;
            let requested_seconds =
                if final_width_stage && max_changes == config.max_changes {
                    // Spend whatever is left on the unrestricted final radius.
                    stage_remaining
                } else if final_width_stage
                    && max_changes.saturating_mul(2) == config.max_changes
                {
                    // k = 128 when max_changes = 256, k = 16 when max_changes = 32. 
                    3.0
                } else if final_width_stage
                    && max_changes.saturating_mul(4) == config.max_changes
                    { // k=64 when max is 256
                        3.0
                    } else {
                    fair_share
                };
            detail.search_seconds = requested_seconds
                .min(stage_remaining)
                .min(remaining);
            if detail.search_seconds <= 0.0 {
                detail.termination = if remaining <= 0.0 { "time_limit" } else { "neighborhood_time_limit" }.into();
                diagnostics.attempts.push(detail);
                if remaining <= 0.0 {
                    diagnostics.termination = RestrictedReoptTermination::TimeLimit; break 'neighborhoods;
                }
                diagnostics.termination = RestrictedReoptTermination::AttemptLimit; break;
            }
            let search_deadline = stage_deadline.capped(detail.search_seconds);
            let search_start = Instant::now();
            let result = backend.search(Options {
                time_limit: detail.search_seconds, node_limit: Some(node_limit),
                seed: mix(seed ^ neighborhood_attempt as u64),
            }, fixings, &center, neighborhood_attempt, search_deadline);
            detail.search_elapsed_seconds = search_start.elapsed().as_secs_f64();
            diagnostics.search_elapsed_seconds += detail.search_elapsed_seconds;
            let report = match result {
                Ok(report) => report,
                Err(error) if timed_out(&error) => {
                    detail.termination = "search_time_limit".into(); detail.message = Some(error.to_string());
                    detail.elapsed_seconds = attempt_start.elapsed().as_secs_f64(); diagnostics.attempts.push(detail);
                    diagnostics.termination = RestrictedReoptTermination::AttemptLimit;
                    continue;
                }
                Err(error) => {
                    detail.termination = "search_error".into(); detail.message = Some(format!("{error:#}"));
                    detail.elapsed_seconds = attempt_start.elapsed().as_secs_f64(); diagnostics.attempts.push(detail);
                    diagnostics.termination = RestrictedReoptTermination::SearchFailure; break 'neighborhoods;
                }
            };
            detail.termination = report.termination.as_str().into(); 
            detail.nodes = report.stats.nodes;
            detail.lp_solves = report.stats.lp_solves; detail.message = report.message;
            detail.residual_lp = report.stats.residual_lp;
            detail.residual_build_seconds += report.stats.residual_build_seconds;
            detail.semantic_branches = report.stats.semantic_branches;
            detail.pruned_radius = report.stats.pruned_radius;
            detail.radius_keep_fixings = report.stats.radius_keep_fixings;
            let entered_nontrivial_tree =
                report.stats.semantic_branches > 0
                || report.stats.nodes > 2;
            if radius_binding && entered_nontrivial_tree {
                jump_to_unrestricted = true;
            }           

            if let Some(candidate) = report.incumbent {
                // Recheck the original model, frozen exterior and actual changed
                // blocks. A backend must not silently widen either restriction.
                let validation_start = Instant::now();
                let validation = bnb::validate_incumbent(instance, &candidate);
                let exterior_ok = fixings.iter().all(|(id, (lo, hi))|
                    candidate.entries.get(id).is_some_and(|x| x >= lo && x <= hi));
                let changes = problem.changed_blocks(state, &candidate, &plan.selected);
                let radius_ok = changes <= max_changes
                    && center.changes(&candidate).is_ok_and(|count| count == changes);
                detail.actual_changes = Some(changes);
                diagnostics.validation_seconds += validation_start.elapsed().as_secs_f64();
                match validation {
                    Ok(objective) if exterior_ok && radius_ok => {
                        diagnostics.final_feasible = true; diagnostics.objective = Some(objective);
                        diagnostics.termination = RestrictedReoptTermination::Feasible;
                        incumbent = Some(candidate);
                    }
                    other => {
                        diagnostics.termination = RestrictedReoptTermination::FinalValidationFailed;
                        detail.termination = "final_validation_failed".into();
                        detail.message = Some(match other {
                            Err(error) => error.to_string(),
                            _ if !exterior_ok => "Candidate violates neighborhood fixings".into(),
                            _ => "Candidate violates semantic radius or block-distance encoding".into(),
                        });
                    }
                }
                detail.elapsed_seconds = attempt_start.elapsed().as_secs_f64(); diagnostics.attempts.push(detail);
                break 'neighborhoods;
            }
            diagnostics.termination = match report.termination {
                Termination::Infeasible => {
                    proven_infeasible.entry(signature.clone())
                        .and_modify(|old| *old = (*old).max(max_changes)).or_insert(max_changes);
                    RestrictedReoptTermination::NeighborhoodInfeasible
                }
                Termination::LpFailure | Termination::NumericalFailure => RestrictedReoptTermination::SearchFailure,
                Termination::Feasible | Termination::Optimal => {
                    detail.message = Some("Search reported success without an incumbent".into());
                    RestrictedReoptTermination::SearchFailure
                }
                _ => RestrictedReoptTermination::AttemptLimit,
            };
            // Releasing every candidate does NOT remove a binding radius. A
            // small-K proof must still permit the next, larger-K attempt.
            let stop = diagnostics.termination == RestrictedReoptTermination::SearchFailure
                || (full_release && max_changes >= plan.selected.len()
                    && report.termination == Termination::Infeasible);
            detail.elapsed_seconds = attempt_start.elapsed().as_secs_f64(); diagnostics.attempts.push(detail);
            if stop { break 'neighborhoods; }
        }
    }
    if incumbent.is_none()
        && matches!(diagnostics.termination, RestrictedReoptTermination::AttemptLimit
            | RestrictedReoptTermination::NeighborhoodLimit | RestrictedReoptTermination::NeighborhoodInfeasible)
        && start.elapsed().as_secs_f64() >= config.time_limit {
        diagnostics.termination = RestrictedReoptTermination::TimeLimit;
    }
    diagnostics.elapsed_seconds = start.elapsed().as_secs_f64();
    Ok(RestrictedReoptResult { incumbent, diagnostics })
}

#[cfg(test)]
#[path = "solver_tests/restricted_reopt_test.rs"]
mod tests;
