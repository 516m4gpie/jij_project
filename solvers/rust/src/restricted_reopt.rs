//! Bounded, context-guided feasibility search around an infeasible assignment.
//!
//! A neighborhood releases WHOLE decision blocks (JobChoice, anonymous
//! ChoiceGroup, or unowned binary), freezes the exterior, and retains every
//! original row. Candidate width grows in the canonical row graph; inside each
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
    lp::Bounds,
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
    /// Total search budget per candidate-width stage, shared by its radii.
    pub initial_attempt_seconds: f64,
    pub max_attempt_seconds: f64,
    /// Attempt zero is canonical; later equal-score choices use seed + attempt.
    pub diversify_ties: bool,
    /// On the last width stage, admit disconnected blocks if there is space.
    /// All candidates are released only when ALL movable blocks fit the caps;
    /// the separate semantic radius still applies.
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
    pub core_blocks: usize,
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
            "local_nodes": self.attempts.iter().map(|a| a.nodes).sum::<u64>(),
            "local_lp_solves": self.attempts.iter().map(|a| a.lp_solves).sum::<u64>(),
            "bound_scope": "restricted_neighborhood", "global_bound_exported": false,
            "strategy": "centered_restricted_feasibility",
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
}

/// Cached sparse block activity intervals. Exactly-one domains are evaluated as
/// a choice of coefficients, not as independent binaries; absent coefficients = 0.
fn make_block(
    key: DecisionBlock, variables: Vec<u64>, domain: Domain,
    lifted: &LiftedModel<'_>, state: &State,
) -> Result<Option<Block>> {
    let (free_count, differs) = match &domain {
        Domain::OneOf(ids) => {
            ensure!(!ids.is_empty(), "Empty effective domain for {key:?}");
            let differs = ids.len() > 1 || variables.iter().any(|id|
                state.entries[id] != if *id == ids[0] { 1.0 } else { 0.0 });
            (if ids.len() > 1 { ids.len() } else { 0 }, differs)
        }
        Domain::Binary(values) => {
            ensure!(!values.is_empty(), "Empty binary domain for {key:?}");
            (usize::from(values.len() > 1), values.len() > 1
                || state.entries[&variables[0]] != f64::from(values[0]))
        }
    };
    if !differs { return Ok(None); }
    let available: BTreeSet<u64> = match &domain {
        Domain::OneOf(ids) => ids.iter().copied().collect(),
        Domain::Binary(_) => variables.iter().copied().collect(),
    };
    // row -> (current activity, minimum available coefficient, maximum, count).
    let mut entries = BTreeMap::<usize, (f64, f64, f64, usize)>::new();
    for &id in &variables {
        let effects = lifted.candidate_effects(id).context("Missing block effects")?;
        for e in &effects.row_effects {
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
    for (row, (current, mut lo, mut hi, count)) in entries {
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
    Ok(Some(Block { key, variables, domain, free_count, effects }))
}

struct Problem<'a, 'b> {
    lifted: &'a LiftedModel<'b>,
    blocks: Vec<Block>,
    row_blocks: Vec<Vec<usize>>,
    activities: Vec<f64>,
    scales: Vec<f64>,
}

impl<'a, 'b> Problem<'a, 'b> {
    fn build(instance: &Instance, lifted: &'a LiftedModel<'b>, state: &State) -> Result<Self> {
        let job_for_group: BTreeMap<_, _> = lifted.jobs().iter()
            .map(|(&job, choice)| (choice.choice_group_id(), job)).collect();
        let mut blocks = Vec::new();
        let mut owned = BTreeSet::new();
        for (&group_id, group) in lifted.choice_groups() {
            let (key, available) = if let Some(&job) = job_for_group.get(&group_id) {
                let domain = lifted.job_domain(job).context("Missing job domain")?;
                (DecisionBlock::Job(job), domain.effective_available.iter().map(|s| s.variable_id).collect())
            } else {
                (DecisionBlock::Choice(group_id), group.available_variable_ids.iter().copied()
                    .filter(|&id| !lifted.is_forbidden_start(id)).collect())
            };
            for &id in &group.variable_ids {
                ensure!(owned.insert(id), "Overlapping choice ownership in re-optimization");
            }
            if let Some(block) = make_block(key, group.variable_ids.clone(), Domain::OneOf(available), lifted, state)? {
                blocks.push(block);
            }
        }
        for (id, variable) in instance.decision_variables() {
            ensure!(variable.kind() == Kind::Binary && variable.substituted_value().is_none(),
                "Re-optimization requires unsubstituted binary variables");
            let id = id.into_inner();
            if owned.contains(&id) { continue; }
            let values: Vec<u8> = [0_u8, 1].into_iter().filter(|&value| {
                let x = f64::from(value);
                x >= variable.bound().lower() && x <= variable.bound().upper()
                    && (value == 0 || !lifted.is_forbidden_start(id))
            }).collect();
            if let Some(block) = make_block(DecisionBlock::Binary(id), vec![id], Domain::Binary(values), lifted, state)? {
                blocks.push(block);
            }
        }
        blocks.sort_by_key(|b| b.key);
        let rows = &lifted.structure().rows;
        // Recompute from the assignment; do not trust incremental repair caches.
        let activities: Vec<f64> = rows.iter().map(|row|
            row.terms.iter().map(|(id, a)| state.entries[id] * a).sum()).collect();
        ensure!(activities.iter().all(|v| v.is_finite()), "Re-optimization row activity overflow");
        let scales = rows.iter().map(|row|
            row.terms.iter().fold(row.rhs.abs(), |s, (_, a)| s.max(a.abs())).max(1e-12)).collect();
        let mut row_blocks = vec![Vec::new(); rows.len()];
        for (b, block) in blocks.iter().enumerate() {
            for e in &block.effects { row_blocks[e.row].push(b); }
        }
        Ok(Self { lifted, blocks, row_blocks, activities, scales })
    }

    fn deficits(&self, lower: &[f64], upper: &[f64]) -> Vec<(usize, bool, f64)> {
        self.lifted.structure().rows.iter().enumerate().filter_map(|(r, row)| {
            if lower[r] > row.rhs + FEASIBILITY_TOL {
                Some((r, false, lower[r] - row.rhs)) // need less activity
            } else if row.equality == Equality::EqualToZero && upper[r] < row.rhs - FEASIBILITY_TOL {
                Some((r, true, row.rhs - upper[r])) // need more activity
            } else { None }
        }).collect()
    }

    fn fixings(&self, state: &State, selected: &BTreeSet<usize>) -> Bounds {
        let mut fixings: Bounds = state.entries.iter().map(|(&id, &v)| (id, (v, v))).collect();
        for &b in selected {
            let block = &self.blocks[b];
            match &block.domain {
                Domain::OneOf(ids) => {
                    // Excluded options stay at zero, even for an inconsistent seed.
                    for &id in &block.variables { fixings.insert(id, (0.0, 0.0)); }
                    if ids.len() == 1 { fixings.insert(ids[0], (1.0, 1.0)); }
                    else { for id in ids { fixings.remove(id); } }
                }
                Domain::Binary(values) => {
                    let id = block.variables[0];
                    if values.len() == 1 {
                        let value = f64::from(values[0]); fixings.insert(id, (value, value));
                    } else { fixings.remove(&id); }
                }
            }
        }
        fixings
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

struct Plan {
    selected: BTreeSet<usize>, core_blocks: usize, free_variables: usize,
    uncovered: Vec<u64>, timed_out: bool,
}

/// Greedy interval cover followed by semantic/generic row-graph expansion.
/// Whole-block release makes this suitable for chained multi-job repairs.
fn plan(
    problem: &Problem<'_, '_>, config: RestrictedReoptConfig,
    attempt: usize, seed: u64, start: Instant,
) -> Result<Plan> {
    let block_cap = grown_usize(config.initial_max_blocks, config.max_blocks, attempt);
    let var_cap = grown_usize(config.initial_max_free_variables, config.max_free_variables, attempt);
    let mut selected = BTreeSet::new();
    let mut free = 0;
    let mut lower = problem.activities.clone();
    let mut upper = lower.clone();
    let mut timed_out = false;
    loop {
        if start.elapsed().as_secs_f64() >= config.time_limit { timed_out = true; break; }
        let deficits = problem.deficits(&lower, &upper);
        if deficits.is_empty() { break; }
        let mut scores = BTreeMap::<usize, f64>::new();
        for (row, increase, need) in deficits {
            for &b in &problem.row_blocks[row] {
                if selected.contains(&b) { continue; }
                let block = &problem.blocks[b];
                if selected.len() >= block_cap || block.free_count > var_cap.saturating_sub(free) { continue; }
                let index = block.effects.binary_search_by_key(&row, |e| e.row).unwrap();
                let e = block.effects[index];
                let gain = if increase { e.upper_delta } else { -e.lower_delta };
                if gain > 0.0 {
                    *scores.entry(b).or_default() += gain.min(need) / problem.scales[row];
                }
            }
        }
        let best = scores.into_iter().max_by(|(a, sa), (b, sb)| {
            // Prefer economical covers; never split a job to satisfy a variable cap.
            let sa = sa / (1.0 + problem.blocks[*a].free_count as f64).sqrt();
            let sb = sb / (1.0 + problem.blocks[*b].free_count as f64).sqrt();
            sa.total_cmp(&sb).then_with(||
                tie_key(*b, attempt, seed, config.diversify_ties)
                    .cmp(&tie_key(*a, attempt, seed, config.diversify_ties)))
        }).map(|(b, _)| b);
        let Some(b) = best else { break; };
        selected.insert(b);
        free += problem.blocks[b].free_count;
        for e in &problem.blocks[b].effects {
            lower[e.row] += e.lower_delta; upper[e.row] += e.upper_delta;
            ensure!(lower[e.row].is_finite() && upper[e.row].is_finite(), "Neighborhood interval overflow");
        }
    }
    let uncovered: Vec<_> = problem.deficits(&lower, &upper).iter()
        .map(|(r, _, _)| problem.lifted.structure().rows[*r].constraint_id).collect();
    let core_blocks = selected.len();
    if !uncovered.is_empty() || timed_out {
        return Ok(Plan { selected, core_blocks, free_variables: free, uncovered, timed_out });
    }
    let mut frontier = selected.clone();
    for _ in 0..attempt {
        if start.elapsed().as_secs_f64() >= config.time_limit { timed_out = true; break; }
        let mut touched = BTreeSet::new();
        for &b in &frontier {
            for e in &problem.blocks[b].effects { touched.insert(e.row); }
        }
        let mut scores = BTreeMap::<usize, usize>::new();
        for row in touched {
            // Count a row once: resource/cumulative/conflict annotations may overlap.
            let semantic = problem.lifted.capacity_view(row).is_some()
                || problem.lifted.conflict_group(row).is_some();
            for &b in &problem.row_blocks[row] {
                if !selected.contains(&b) { *scores.entry(b).or_default() += if semantic { 3 } else { 1 }; }
            }
        }
        let mut neighbors: Vec<_> = scores.into_iter().collect();
        neighbors.sort_by(|(a, sa), (b, sb)| sb.cmp(sa).then_with(||
            tie_key(*a, attempt, seed, config.diversify_ties)
                .cmp(&tie_key(*b, attempt, seed, config.diversify_ties))));
        frontier.clear();
        for (b, _) in neighbors {
            let added = problem.blocks[b].free_count;
            if selected.len() < block_cap && added <= var_cap.saturating_sub(free) {
                selected.insert(b); frontier.insert(b); free += added;
            }
        }
        if frontier.is_empty() { break; }
    }
    if config.allow_full_release && attempt + 1 == config.max_attempts && !timed_out {
        let mut remaining: Vec<_> = (0..problem.blocks.len()).filter(|b| !selected.contains(b)).collect();
        remaining.sort_by_key(|&b| tie_key(b, attempt, seed, config.diversify_ties));
        for b in remaining {
            let added = problem.blocks[b].free_count;
            if selected.len() < block_cap && added <= var_cap.saturating_sub(free) {
                selected.insert(b); free += added;
            }
        }
    }
    Ok(Plan { selected, core_blocks, free_variables: free, uncovered, timed_out })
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
    let mut workspace: Option<bnb::RestrictedSearch<'_>> = None;
    reoptimize_with_centered_search(instance, lifted, state, config, seed, |mut options, fixings, center| {
        let setup_start = Instant::now();
        if workspace.is_none() { workspace = Some(bnb::RestrictedSearch::new(instance)?); }
        options.time_limit = (options.time_limit - setup_start.elapsed().as_secs_f64()).max(0.0);
        workspace.as_mut().unwrap().solve_centered(options, fixings, center)
    })
}

// Preserve the existing two-argument injection seam without editing test files.
// Injected backends still undergo exterior, radius and original-model validation.
#[cfg(test)]
fn reoptimize_with_search<F>(
    instance: &Instance, lifted: &LiftedModel<'_>, state: &State,
    config: RestrictedReoptConfig, seed: u64, mut search: F,
) -> Result<RestrictedReoptResult>
where F: FnMut(Options, &Bounds) -> Result<SearchReport> {
    reoptimize_with_centered_search(instance, lifted, state, config, seed,
        |options, fixings, _center| search(options, fixings))
}

fn reoptimize_with_centered_search<F>(
    instance: &Instance, lifted: &LiftedModel<'_>, state: &State,
    config: RestrictedReoptConfig, seed: u64, mut search: F,
) -> Result<RestrictedReoptResult>
where F: FnMut(Options, &Bounds, &CenteredNeighborhood) -> Result<SearchReport> {
    let start = Instant::now();
    config.validate()?;
    bnb::validate_binary_assignment(instance, state)?;
    let checked = instance.evaluate(state, ATol::new(FEASIBILITY_TOL)?)?;
    ensure!(checked.objective().is_finite(), "Non-finite seed objective");
    let mut diagnostics = RestrictedReoptDiagnostics {
        termination: RestrictedReoptTermination::AttemptLimit,
        initial_violated_constraint_ids: Vec::new(), attempts: Vec::new(),
        final_feasible: false, objective: None, elapsed_seconds: 0.0, seed,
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
    let problem = Problem::build(instance, lifted, state)?;
    diagnostics.initial_violated_constraint_ids = problem.deficits(&problem.activities, &problem.activities)
        .iter().map(|(r, _, _)| lifted.structure().rows[*r].constraint_id).collect();
    // No row cache mismatch can silently become a successful heuristic result.
    ensure!(!diagnostics.initial_violated_constraint_ids.is_empty(),
        "Original model and lifted rows disagree on seed feasibility");
    if problem.blocks.is_empty() {
        diagnostics.termination = RestrictedReoptTermination::NoMovableBlocks;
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
        let planning_start = Instant::now();
        let plan = plan(&problem, config, neighborhood_attempt, seed, start)?;
        let signature: Vec<_> = plan.selected.iter().copied().collect();
        let full_release = plan.selected.len() == problem.blocks.len();
        let node_limit = grown_u64(config.initial_node_limit, config.max_node_limit, neighborhood_attempt);
        let fixings = problem.fixings(state, &plan.selected);
        let radii = change_radii(config, plan.selected.len());
        let stage_budget = grown_seconds(config, neighborhood_attempt)
            .min((config.time_limit - start.elapsed().as_secs_f64()).max(0.0));
        let stage_start = Instant::now();
        for (radius_attempt, &max_changes) in radii.iter().enumerate() {
            let attempt_start = if radius_attempt == 0 { planning_start } else { Instant::now() };
            let center = problem.center(state, &plan.selected, max_changes);
            let mut detail = AttemptDiagnostics {
                attempt: diagnostics.attempts.len(), neighborhood_attempt, radius_attempt,
                max_changes, unavoidable_changes: center.unavoidable_changes, actual_changes: None,
                block_cap: grown_usize(config.initial_max_blocks, config.max_blocks, neighborhood_attempt),
                variable_cap: grown_usize(config.initial_max_free_variables, config.max_free_variables, neighborhood_attempt),
                node_limit, search_seconds: 0.0, core_blocks: plan.core_blocks,
                blocks: signature.iter().map(|&b| problem.blocks[b].key).collect(),
                free_variables: plan.free_variables,
                fixed_variables: instance.decision_variables().len() - plan.free_variables,
                uncovered_constraint_ids: plan.uncovered.clone(), full_release,
                termination: String::new(), nodes: 0, lp_solves: 0,
                semantic_branches: 0, pruned_radius: 0, radius_keep_fixings: 0,
                elapsed_seconds: attempt_start.elapsed().as_secs_f64(), message: None,
            };
            if plan.timed_out {
                detail.termination = "planning_time_limit".into(); diagnostics.attempts.push(detail);
                diagnostics.termination = RestrictedReoptTermination::TimeLimit; break 'neighborhoods;
            }
            if !detail.uncovered_constraint_ids.is_empty() {
                // Even unrestricted movement inside this candidate set cannot
                // cover a row interval: widening K cannot help this stage.
                detail.termination = "insufficient_row_coverage".into(); diagnostics.attempts.push(detail);
                diagnostics.termination = RestrictedReoptTermination::NeighborhoodLimit; break;
            }
            if proven_infeasible.get(&signature).is_some_and(|&proven_radius| max_changes <= proven_radius) {
                detail.termination = "duplicate_proven_infeasible".into(); diagnostics.attempts.push(detail);
                diagnostics.termination = RestrictedReoptTermination::NeighborhoodInfeasible; continue;
            }
            let remaining =
                (config.time_limit - start.elapsed().as_secs_f64()).max(0.0);
            let stage_remaining =
                (stage_budget - stage_start.elapsed().as_secs_f64()).max(0.0);
            let radii_left = radii.len() - radius_attempt;
            let fair_share = stage_remaining / radii_left as f64;

            // On the final candidate-width stage, use the budget policy learned from
            // medium_02: give K=16 a short chance, then reserve real time for K=32.
            let final_width_stage = neighborhood_attempt + 1 == config.max_attempts;
            let requested_seconds =
                if final_width_stage && max_changes == config.max_changes {
                    35.0
                } else if final_width_stage
                    && max_changes.saturating_mul(2) == config.max_changes
                {
                    15.0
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
            let result = search(Options {
                time_limit: detail.search_seconds, node_limit: Some(node_limit),
                seed: mix(seed ^ neighborhood_attempt as u64),
            }, &fixings, &center);
            let report = match result {
                Ok(report) => report,
                Err(error) => {
                    detail.termination = "search_error".into(); detail.message = Some(format!("{error:#}"));
                    detail.elapsed_seconds = attempt_start.elapsed().as_secs_f64(); diagnostics.attempts.push(detail);
                    diagnostics.termination = RestrictedReoptTermination::SearchFailure; break 'neighborhoods;
                }
            };
            detail.termination = report.termination.as_str().into(); detail.nodes = report.stats.nodes;
            detail.lp_solves = report.stats.lp_solves; detail.message = report.message;
            detail.semantic_branches = report.stats.semantic_branches;
            detail.pruned_radius = report.stats.pruned_radius;
            detail.radius_keep_fixings = report.stats.radius_keep_fixings;
            if let Some(candidate) = report.incumbent {
                // Recheck the original model, frozen exterior and actual changed
                // blocks. A backend must not silently widen either restriction.
                let validation = bnb::validate_incumbent(instance, &candidate);
                let exterior_ok = fixings.iter().all(|(id, (lo, hi))|
                    candidate.entries.get(id).is_some_and(|x| x >= lo && x <= hi));
                let changes = problem.changed_blocks(state, &candidate, &plan.selected);
                let radius_ok = changes <= max_changes
                    && center.changes(&candidate).is_ok_and(|count| count == changes);
                detail.actual_changes = Some(changes);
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
