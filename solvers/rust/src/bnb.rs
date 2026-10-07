// defines several supporting enums and structs for configs, stats, reporting, termination status, node structure.
// Plain optimization uses DFS; centered restricted feasibility uses a priority queue.
use crate::lp::{Bounds, LocalRow, LpRelaxation, LpResult, LpStatus, ResidualLpSize, ResidualModel, ResidualSeed};
use crate::search_budget::{Deadline, timed_out};
use anyhow::{Result, ensure};
use ommx::{ATol, Evaluate, Instance, Kind, Sense, VariableID, v1::State};
use serde_json::{Value, json};
use std::{cmp::Ordering, collections::{BinaryHeap, HashMap, HashSet}, time::Instant};

pub const INTEGRAL_TOL: f64 = 1e-7;
pub const FEASIBILITY_TOL: f64 = 1e-6;
pub const OBJECTIVE_ABS_TOL: f64 = 1e-6;
pub const OBJECTIVE_REL_TOL: f64 = 1e-9;

//TERMINATION
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Termination {
    /// A validated incumbent was found; optimality was not requested.
    Feasible,
    Optimal,
    Infeasible,
    TimeLimit,
    NodeLimit,
    LpLimit,
    LpFailure,
    NumericalFailure,
}
impl Termination {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Feasible => "feasible",
            Self::Optimal => "optimal_within_tolerances",
            Self::Infeasible => "infeasible",
            Self::TimeLimit => "time_limit",
            Self::NodeLimit => "node_limit",
            Self::LpLimit => "lp_limit",
            Self::LpFailure => "lp_failure",
            Self::NumericalFailure => "numerical_failure",
        }
    }
}

/// Feasibility search still uses the original LP objective as a search guide,
/// but stops at its first validated integer point and exports no dual bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchGoal { Optimize, FirstFeasible }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchScope { OriginalModel, RootRestricted }

/// One KEEP literal per disjoint decision block. For an exactly-one block this
/// is (repaired_start_id, 1); for a standalone binary it is (id, repaired_value).
/// The caller must derive these from validated, disjoint lifted domains.
/// A malformed one-hot seed (zero/multiple selected options) contributes one
/// unavoidable change instead: every feasible choice differs from that seed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CenteredNeighborhood {
    pub keep_values: Vec<(u64, u8)>,
    pub unavoidable_changes: usize,
    pub max_changes: usize,
}

impl CenteredNeighborhood {
    fn validate(&self, instance: &Instance) -> Result<()> {
        let mut seen = HashSet::new();
        for &(id, value) in &self.keep_values {
            ensure!(value <= 1, "KEEP value must be binary");
            ensure!(seen.insert(id), "Duplicate KEEP variable {id}");
            ensure!(instance.decision_variables().contains_key(&VariableID::from(id)),
                "Unknown KEEP variable {id}");
        }
        Ok(())
    }

    fn radius_row(&self) -> LocalRow {
        // unavoidable + sum_{seed=1}(1-x) + sum_{seed=0}x <= K.
        let ones = self.keep_values.iter().filter(|(_, v)| *v == 1).count();
        LocalRow {
            terms: self.keep_values.iter().map(|&(id, value)|
                (id, if value == 1 { -1.0 } else { 1.0 })).collect(),
            upper: self.max_changes as f64 - self.unavoidable_changes as f64 - ones as f64,
        }
    }

    pub(crate) fn changes(&self, state: &State) -> Result<usize> {
        let mut changes = self.unavoidable_changes;
        for &(id, value) in &self.keep_values {
            let x = state.entries.get(&id)
                .ok_or_else(|| anyhow::anyhow!("Candidate omitted KEEP variable {id}"))?;
            ensure!(*x == 0.0 || *x == 1.0, "Nonbinary KEEP variable {id}");
            changes += usize::from(*x != f64::from(value));
        }
        Ok(changes)
    }

    fn domain(instance: &Instance, root: &Bounds, bounds: &Bounds, id: u64) -> (f64, f64) {
        let variable = &instance.decision_variables()[&VariableID::from(id)];
        let (lo, hi) = bounds.get(&id).or_else(|| root.get(&id)).copied().unwrap_or((0.0, 1.0));
        (lo.max(variable.bound().lower()).max(0.0).ceil(),
         hi.min(variable.bound().upper()).min(1.0).floor())
    }

    /// A bound on distance, not a guessed distance from a fractional LP point.
    fn commitments(&self, instance: &Instance, root: &Bounds, bounds: &Bounds) -> (usize, usize) {
        let mut changed = self.unavoidable_changes;
        let mut committed = self.unavoidable_changes;
        for &(id, value) in &self.keep_values {
            let (lo, hi) = Self::domain(instance, root, bounds, id);
            let value = f64::from(value);
            changed += usize::from(value < lo || value > hi);
            committed += usize::from(lo == hi);
        }
        (changed, committed)
    }

    fn propagate(&self, instance: &Instance, root: &Bounds, bounds: &mut Bounds) -> Option<usize> {
        let (changed, _) = self.commitments(instance, root, bounds);
        if changed > self.max_changes { return None; }
        let mut fixed = 0;
        if changed == self.max_changes {
            for &(id, value) in &self.keep_values {
                let (lo, hi) = Self::domain(instance, root, bounds, id);
                if lo < hi {
                    let value = f64::from(value);
                    bounds.insert(id, (value, value));
                    fixed += 1;
                }
            }
        }
        Some(fixed)
    }

    fn branch(&self, instance: &Instance, root: &Bounds, bounds: &Bounds, values: &HashMap<u64, f64>)
        -> Option<(u64, f64)>
    {
        // Prefer a fractional KEEP literal; if all are integral in this LP but
        // alternatives remain fractional, commit a still-unfixed KEEP decision.
        let mut fractional: Option<(u64, f64)> = None;
        let mut unresolved = None;
        for &(id, _) in &self.keep_values {
            let (lo, hi) = Self::domain(instance, root, bounds, id);
            if lo >= hi { continue; }
            let value = values[&id];
            if unresolved.is_none() { unresolved = Some((id, value)); }
            if (value - value.round()).abs() > INTEGRAL_TOL
                && fractional.is_none_or(|(old_id, old)| {
                    (value - 0.5).abs() < (old - 0.5).abs()
                        || ((value - 0.5).abs() == (old - 0.5).abs() && id < old_id)
                }) {
                fractional = Some((id, value));
            }
        }
        fractional.or(unresolved)
    }
}

//OPTIONS
#[derive(Debug, Clone, Copy)]
pub struct Options {
    pub time_limit: f64,
    //for diagnostics/tests. None means no node cap.
    pub node_limit: Option<u64>,
    pub seed: u64,
}

//STATS
#[derive(Debug, Default)]
pub struct Statistics {
    pub nodes: u64,
    pub lp_solves: u64,
    pub branches: u64,
    pub pruned_infeasible: u64,
    pub pruned_bound: u64,
    pub pruned_radius: u64,
    pub radius_keep_fixings: u64,
    pub semantic_branches: u64,
    pub incumbent_updates: u64,
    pub warm_start_accepted: bool,
    pub max_depth: usize,
    pub peak_open_nodes: usize,
    pub first_feasible_seconds: Option<f64>,
    pub setup_seconds: f64,
    pub lp_seconds: f64,
    pub validation_seconds: f64,
    pub elapsed_seconds: f64,
    pub residual_lp: Option<ResidualLpSize>,
    pub residual_build_seconds: f64,
}

//FINAL OUTPUT
#[derive(Debug)]
pub struct SearchReport {
    pub goal: SearchGoal,
    pub scope: SearchScope,
    pub root_fixed_variables: usize,
    pub semantic_radius: Option<usize>,
    pub center_blocks: usize,
    pub incumbent_changes: Option<usize>,
    pub incumbent: Option<State>,
    pub objective: Option<f64>,
    // lower bound for minimization; upper bound for maximization. None = unavailable.
    pub best_bound: Option<f64>,
    pub relative_gap: Option<f64>,
    pub termination: Termination,
    pub unresolved_nodes: usize,
    pub message: Option<String>,
    pub stats: Statistics,
    pub seed: u64,
    pub minimize: bool,
}
impl SearchReport {
    pub fn to_json(&self) -> Value {
        let s = &self.stats;
        json!({
            "algorithm": "binary_lp_bnb_b0", "termination": self.termination.as_str(),
            "feasible": self.incumbent.is_some(), "objective": self.objective,
            "best_bound": self.best_bound, "relative_gap": self.relative_gap,
            "bound_direction": if self.minimize { "lower" } else { "upper" },
            "search_goal": match self.goal { SearchGoal::Optimize => "optimize", SearchGoal::FirstFeasible => "first_feasible" },
            "bound_scope": match self.scope { SearchScope::OriginalModel => "original_model", SearchScope::RootRestricted => "restricted_neighborhood" },
            "root_fixed_variables": self.root_fixed_variables,
            "semantic_radius": self.semantic_radius, "center_blocks": self.center_blocks,
            "incumbent_changes": self.incumbent_changes,
            "node_selection": if self.semantic_radius.is_some() { "changes_then_commitment_then_depth_then_lp" } else { "depth_first" },
            "bound_provenance": if self.goal == SearchGoal::FirstFeasible {
                "not exported by feasibility search"
            } else { "optimal LP relaxations over the search frontier in bound_scope" },
            "unresolved_nodes": self.unresolved_nodes, "message": self.message,
            "nodes": s.nodes, "lp_solves": s.lp_solves, "branches": s.branches,
            "pruned_infeasible": s.pruned_infeasible, "pruned_bound": s.pruned_bound,
            "pruned_radius": s.pruned_radius, "radius_keep_fixings": s.radius_keep_fixings,
            "semantic_branches": s.semantic_branches,
            "incumbent_updates": s.incumbent_updates, "max_depth": s.max_depth,
            "warm_start_accepted": s.warm_start_accepted,
            "peak_open_nodes": s.peak_open_nodes,
            "first_feasible_seconds": s.first_feasible_seconds,
            "setup_seconds": s.setup_seconds, "lp_seconds": s.lp_seconds,
            "validation_seconds": s.validation_seconds, "elapsed_seconds": s.elapsed_seconds,
            "residual_lp": s.residual_lp.map(|d| json!({
                "columns": d.columns, "rows": d.rows, "nonzeros": d.nonzeros,
                "fixed_columns": d.fixed_columns,
                "constant_rows_removed": d.constant_rows_removed,
                "constant_infeasible": d.constant_infeasible,
                "indexed_build": d.indexed_build, "source_rows_visited": d.source_rows_visited,
            })),
            "residual_build_seconds": s.residual_build_seconds,
            "seed": self.seed, "deterministic": true,
            "integrality_tolerance": INTEGRAL_TOL, "feasibility_tolerance": FEASIBILITY_TOL,
            "objective_absolute_tolerance": OBJECTIVE_ABS_TOL,
            "objective_relative_tolerance": OBJECTIVE_REL_TOL,
            "custom_propagation": self.semantic_radius.is_some()
        })
    }
}
//TREE NODE STRUCTURE
#[derive(Debug, Clone)]
struct Node {
    // Every ancestor branch/propagation fixing, never just the latest branch.
    // The immutable exterior is shared by the search, not copied per open node.
    bounds: Bounds,
    // minimize sign*objective, so the search logic is identical for both senses. everything is a min problem
    lower: f64,
    depth: usize,
}

struct RankedNode {
    node: Node,
    changed: usize,
    committed: usize,
    sequence: u64,
}
impl PartialEq for RankedNode {
    fn eq(&self, other: &Self) -> bool { self.cmp(other) == Ordering::Equal }
}
impl Eq for RankedNode {}
impl PartialOrd for RankedNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> { Some(self.cmp(other)) }
}
impl Ord for RankedNode {
    fn cmp(&self, other: &Self) -> Ordering {
        // BinaryHeap pops the largest: fewer changes, more committed decisions,
        // deeper nodes, then a better inherited LP bound and stable FIFO ties.
        other.changed.cmp(&self.changed)
            .then_with(|| self.committed.cmp(&other.committed))
            .then_with(|| self.node.depth.cmp(&other.node.depth))
            .then_with(|| other.node.lower.total_cmp(&self.node.lower))
            .then_with(|| other.sequence.cmp(&self.sequence))
    }
}

struct Frontier<'a> {
    instance: &'a Instance,
    root_bounds: &'a Bounds,
    center: Option<&'a CenteredNeighborhood>,
    stack: Vec<Node>,
    heap: BinaryHeap<RankedNode>,
    sequence: u64,
}
impl<'a> Frontier<'a> {
    fn new(instance: &'a Instance, root_bounds: &'a Bounds, center: Option<&'a CenteredNeighborhood>) -> Self {
        Self { instance, root_bounds, center, stack: Vec::new(), heap: BinaryHeap::new(), sequence: 0 }
    }
    fn push(&mut self, node: Node) {
        if let Some(center) = self.center {
            let (changed, committed) = center.commitments(self.instance, self.root_bounds, &node.bounds);
            self.heap.push(RankedNode { node, changed, committed, sequence: self.sequence });
            self.sequence += 1;
        } else { self.stack.push(node); }
    }
    fn pop(&mut self) -> Option<Node> {
        if self.center.is_some() { self.heap.pop().map(|entry| entry.node) }
        else { self.stack.pop() }
    }
    fn len(&self) -> usize { self.stack.len() + self.heap.len() }
    fn is_empty(&self) -> bool { self.len() == 0 }
    fn lower_bound(&self, initial: f64) -> f64 {
        self.stack.iter().map(|node| node.lower)
            .chain(self.heap.iter().map(|entry| entry.node.lower)).fold(initial, f64::min)
    }
}

/// Run plain B&B without an initial incumbent or any constructive heuristic.
pub fn solve_with_report(instance: &Instance, time_limit: f64, seed: u64) -> Result<SearchReport> {
    solve_with_options(
        instance,
        Options {
            time_limit,
            node_limit: None,
            seed,
        },
    )
}

/// Primal incumbent warm start. This is not an LP basis warm start: all original
/// constraints remain in the search, and no variables are fixed to the seed.
/// The seed is validated and its objective recomputed before any bound pruning.
/// Passing None runs the same plain B&B as solve_with_report.
pub fn solve_with_report_and_incumbent(
    instance: &Instance,
    time_limit: f64,
    seed: u64,
    incumbent: Option<&State>,
) -> Result<SearchReport> {
    solve_with_options_and_incumbent(
        instance, Options { time_limit, node_limit: None, seed }, incumbent,
    )
}

/// Run plain B&B with explicit limits and no initial incumbent.
pub fn solve_with_options(instance: &Instance, options: Options) -> Result<SearchReport> {
    solve_with_options_and_incumbent(instance, options, None)
}

pub fn solve_with_options_and_incumbent(
    instance: &Instance,
    options: Options,
    incumbent: Option<&State>,
) -> Result<SearchReport> {
    let start = Instant::now();
    validate_input(instance, options)?;
    // Lazily construct once: zero budget still returns a validated seed without an LP.
    let mut lp = None;
    search_with_incumbent(instance, options, start, incumbent, |bounds, remaining| {
        if lp.is_none() {
            lp = Some(LpRelaxation::new(instance)?);
        }
        let remaining = remaining.min(options.time_limit - start.elapsed().as_secs_f64());
        lp.as_mut().unwrap().solve(bounds, remaining.max(0.0))
    })
}

/// Reusable LP workspace for independently rooted restricted searches. Every
/// call gets a fresh tree and receives ALL fixings; only the LP model is reused.
/// No local incumbent, frontier, or bound is carried into another search.
pub struct RestrictedSearch<'a> {
    instance: &'a Instance,
    residual: Option<ResidualModel>,
    lp: Option<LpRelaxation>,
    lp_center: Option<CenteredNeighborhood>,
    residual_epoch: Option<usize>,
}

impl<'a> RestrictedSearch<'a> {
    pub fn new(instance: &'a Instance) -> Result<Self> {
        Self::new_with_deadline(instance, Deadline::unlimited())
    }

    pub(crate) fn new_with_deadline(instance: &'a Instance, deadline: Deadline) -> Result<Self> {
        validate_input_checked(instance, Options { time_limit: 0.0, node_limit: None, seed: 0 }, deadline)?;
        Ok(Self { instance, residual: None, lp: None, lp_center: None, residual_epoch: None })
    }

    pub fn solve(
        &mut self, options: Options, fixings: &Bounds, goal: SearchGoal,
    ) -> Result<SearchReport> {
        self.solve_internal(options, fixings, goal, None)
    }

    /// An infeasible center is guidance, never an incumbent or objective cutoff.
    pub fn solve_centered(
        &mut self, options: Options, fixings: &Bounds, center: &CenteredNeighborhood,
    ) -> Result<SearchReport> {
        self.solve_internal(options, fixings, SearchGoal::FirstFeasible, Some(center))
    }

    /// The reopt caller owns the neighborhood epoch: it changes whenever the
    /// exterior changes, and stays fixed only while trying radii of that width.
    /// Preparation is explicitly outside every radius's tree-search slice.
    pub(crate) fn prepare_indexed(
        &mut self, fixings: &Bounds, seed: &ResidualSeed<'_, '_>, epoch: usize, deadline: Deadline,
    ) -> Result<ResidualLpSize> {
        deadline.check()?;
        if self.residual_epoch == Some(epoch) {
            if let Some(model) = &self.residual { return Ok(model.size()); }
        }
        self.lp = None; self.lp_center = None;
        self.residual = None; self.residual_epoch = None;
        validate_root_fixings(self.instance, fixings, deadline)?;
        let model = ResidualModel::from_seed(self.instance, fixings, seed, FEASIBILITY_TOL, deadline)?;
        let size = model.size();
        self.residual = Some(model); self.residual_epoch = Some(epoch);
        Ok(size)
    }

    pub(crate) fn prepare_radius(
        &mut self, center: &CenteredNeighborhood, epoch: usize, deadline: Deadline,
    ) -> Result<()> {
        deadline.check()?;
        ensure!(self.residual_epoch == Some(epoch) && self.residual.is_some(),
            "Radius preparation requires the current neighborhood residual");
        center.validate(self.instance)?;
        if self.lp_center.as_ref() != Some(center) || self.lp.is_none() {
            self.lp = None; self.lp_center = None;
            let lp = self.residual.as_ref().unwrap().relaxation(&[center.radius_row()], deadline)?;
            // HiGHS model loading is not preemptible. Do not start the tree if
            // that individual call exhausted the parent stage's deadline.
            deadline.check()?;
            self.lp = Some(lp); self.lp_center = Some(center.clone());
        }
        deadline.check()
    }

    /// No lazy construction here: an unprepared or stale cache is an error,
    /// never a reason to spend the tree slice rebuilding the original model.
    pub(crate) fn solve_prepared_centered(
        &mut self, mut options: Options, fixings: &Bounds, center: &CenteredNeighborhood,
        epoch: usize, deadline: Deadline,
    ) -> Result<SearchReport> {
        let start = Instant::now();
        ensure!(options.time_limit.is_finite() && options.time_limit >= 0.0,
            "Time limit must be finite and nonnegative");
        ensure!(self.residual_epoch == Some(epoch) && self.residual.is_some()
            && self.lp_center.as_ref() == Some(center) && self.lp.is_some(),
            "Search requires the prepared neighborhood and radius");
        options.time_limit = options.time_limit.min(deadline.remaining());
        let residual = self.residual.as_ref().unwrap();
        let lp = self.lp.as_mut().unwrap();
        let mut report = search_with_guidance(self.instance, options, start, None, fixings,
            SearchGoal::FirstFeasible, SearchScope::RootRestricted, Some(center),
            Some(&residual.fixed_values), |bounds, remaining| {
                deadline.check()?;
                lp.solve(bounds, remaining.min(deadline.remaining()))
            })?;
        report.stats.residual_lp = lp.residual_size().or(Some(residual.size()));
        Ok(report)
    }

    fn solve_internal(
        &mut self, options: Options, fixings: &Bounds, goal: SearchGoal,
        center: Option<&CenteredNeighborhood>,
    ) -> Result<SearchReport> {
        let start = Instant::now();
        ensure!(options.time_limit.is_finite() && options.time_limit >= 0.0,
            "Time limit must be finite and nonnegative");
        if let Some(center) = center { center.validate(self.instance)?; }
        if options.time_limit == 0.0 || options.node_limit == Some(0) {
            validate_root_fixings(self.instance, fixings, Deadline::unlimited())?;
            return search_with_guidance(self.instance, options, start, None, fixings, goal,
                SearchScope::RootRestricted, center, None,
                |_, _| anyhow::bail!("Zero-budget search must not call the LP"));
        }
        let build_start = Instant::now();
        let deadline = Deadline::new(start, options.time_limit);
        // Public generic calls provide no epoch and own their all-in budget.
        // The reopt path instead uses explicit prepare/search phases above.
        {
            self.lp = None;
            self.residual = None; self.residual_epoch = None;
            let prepared = (|| {
                validate_root_fixings(self.instance, fixings, deadline)?;
                ResidualModel::new(self.instance, fixings, FEASIBILITY_TOL, deadline)
            })();
            match prepared {
                Ok(model) => { self.residual = Some(model); }
                Err(error) if timed_out(&error) => {
                    let mut report = search_with_guidance(self.instance,
                        Options { time_limit: 0.0, ..options }, start, None, fixings, goal,
                        SearchScope::RootRestricted, center, None,
                        |_, _| anyhow::bail!("Preparation timeout must not call the LP"))?;
                    report.message = Some(error.to_string());
                    report.stats.residual_build_seconds = build_start.elapsed().as_secs_f64();
                    return Ok(report);
                }
                Err(error) => return Err(error),
            }
        }
        let build_seconds = build_start.elapsed().as_secs_f64();
        // Generic entry points keep their original all-in solve contract.
        // Explicitly prepared reopt searches use the methods above instead.
        if self.lp_center.as_ref() != center {
            self.lp = None;
            self.lp_center = center.cloned();
        }
        let instance = self.instance;
        let lp = &mut self.lp;
        let residual = self.residual.as_ref().unwrap();
        let mut report = search_with_guidance(instance, options, start, None, fixings, goal,
            SearchScope::RootRestricted, center, Some(&residual.fixed_values), |bounds, remaining| {
                if lp.is_none() {
                    let rows: Vec<_> = center.map(CenteredNeighborhood::radius_row).into_iter().collect();
                    *lp = Some(residual.relaxation(&rows, deadline)?);
                }
                let remaining = remaining.min(options.time_limit - start.elapsed().as_secs_f64());
                lp.as_mut().unwrap().solve(bounds, remaining.max(0.0))
            })?;
        report.stats.residual_lp = self.lp.as_ref().and_then(LpRelaxation::residual_size)
            .or(Some(residual.size()));
        report.stats.residual_build_seconds = build_seconds;
        Ok(report)
    }
}

/// Bounds/proofs from this entry point belong ONLY to the restricted model.
pub fn solve_with_options_and_fixings(
    instance: &Instance, options: Options, fixings: &Bounds,
) -> Result<SearchReport> {
    RestrictedSearch::new(instance)?.solve(options, fixings, SearchGoal::Optimize)
}

pub fn find_feasible_with_options_and_fixings(
    instance: &Instance, options: Options, fixings: &Bounds,
) -> Result<SearchReport> {
    RestrictedSearch::new(instance)?.solve(options, fixings, SearchGoal::FirstFeasible)
}

fn validate_root_fixings(instance: &Instance, fixings: &Bounds, deadline: Deadline) -> Result<()> {
    deadline.check()?;
    let mut work = 0;
    for (&id, &(lower, upper)) in fixings {
        deadline.poll(&mut work)?;
        ensure!(lower.is_finite() && lower == upper && (lower == 0.0 || lower == 1.0),
            "Root fixing for variable {id} must be exactly (0,0) or (1,1)");
        let variable = instance.decision_variables().get(&VariableID::from(id))
            .ok_or_else(|| anyhow::anyhow!("Unknown root-fixing variable {id}"))?;
        ensure!(lower >= variable.bound().lower() && lower <= variable.bound().upper(),
            "Root fixing violates original bounds for variable {id}");
    }
    deadline.check()
}

/// Validate a complete binary assignment, without requiring row feasibility.
pub(crate) fn validate_binary_assignment(instance: &Instance, state: &State) -> Result<()> {
    ensure!(state.entries.len() == instance.decision_variables().len(),
        "Assignment must contain exactly the original decision variables");
    for (id, variable) in instance.decision_variables() {
        let id = id.into_inner();
        let value = state.entries.get(&id)
            .ok_or_else(|| anyhow::anyhow!("Assignment omitted variable {id}"))?;
        ensure!(value.is_finite() && (*value == 0.0 || *value == 1.0),
            "Assignment must be binary and finite for variable {id}");
        ensure!(*value >= variable.bound().lower() && *value <= variable.bound().upper(),
            "Assignment violates original bounds for variable {id}");
    }
    Ok(())
}

/// Reject missing/extra IDs, nonfinite or nonbinary entries, and any original-
/// model violation. Invalid supplied seeds are errors, never pruning cutoffs.
pub(crate) fn validate_incumbent(instance: &Instance, state: &State) -> Result<f64> {
    validate_binary_assignment(instance, state)?;
    let checked = instance.evaluate(state, ATol::new(FEASIBILITY_TOL)?)?;
    ensure!(checked.feasible(), "Warm start is infeasible in the original model");
    ensure!(checked.objective().is_finite(), "Warm start objective is non-finite");
    Ok(*checked.objective())
}

//REJECT UNSUPPORTED PROBLEMS
fn validate_input(instance: &Instance, options: Options) -> Result<()> {
    validate_input_checked(instance, options, Deadline::unlimited())
}

fn validate_input_checked(instance: &Instance, options: Options, deadline: Deadline) -> Result<()> {
    deadline.check()?;
    let mut work = 0;
    ensure!(
        options.time_limit.is_finite() && options.time_limit >= 0.0,
        "Time limit must be finite and nonnegative"
    );
    ensure!(
        !instance.decision_variables().is_empty(),
        "Empty models are not supported by this baseline"
    );
    ensure!(
        instance.removed_constraints().is_empty(),
        "Expected an untransformed model"
    );
    for v in instance.decision_variables().values() {
        deadline.poll(&mut work)?;
        ensure!(v.kind() == Kind::Binary && v.substituted_value().is_none(),
            "B0 supports unsubstituted binary variables only");
    }
    for f in std::iter::once(instance.objective())
        .chain(instance.constraints().values().map(|c| &c.function))
    {
        deadline.poll(&mut work)?;
        ensure!(
            f.as_linear().is_some(),
            "B0 supports linear expressions only"
        );
        ensure!(f.constant_term().is_finite(), "Non-finite model coefficient");
        for (_, c) in f.linear_terms() {
            deadline.poll(&mut work)?;
            ensure!(c.into_inner().is_finite(), "Non-finite model coefficient");
        }
    }
    deadline.check()
}

// Preserve the original cold-search test seam for existing bnb_test.rs tests.
#[cfg(test)]
fn search<F>(
    instance: &Instance,
    options: Options,
    start: Instant,
    solve_lp: F,
) -> Result<SearchReport>
where
    F: FnMut(&Bounds, f64) -> Result<LpResult>,
{
    search_with_incumbent(instance, options, start, None, solve_lp)
}

//MAIN BNB LOOP
// Both entry points share this loop; only the initial primal incumbent differs.
fn search_with_incumbent<F>(
    instance: &Instance,
    options: Options,
    start: Instant,
    incumbent: Option<&State>,
    solve_lp: F,
) -> Result<SearchReport>
where
    F: FnMut(&Bounds, f64) -> Result<LpResult>,
{
    search_with_root_bounds(instance, options, start, incumbent, &Bounds::new(),
        SearchGoal::Optimize, SearchScope::OriginalModel, solve_lp)
}

fn search_with_root_bounds<F>(
    instance: &Instance,
    options: Options,
    start: Instant,
    incumbent: Option<&State>,
    root_bounds: &Bounds,
    goal: SearchGoal,
    scope: SearchScope,
    solve_lp: F,
) -> Result<SearchReport>
where
    F: FnMut(&Bounds, f64) -> Result<LpResult>,
{
    search_with_guidance(instance, options, start, incumbent, root_bounds, goal, scope, None, None, solve_lp)
}

fn search_with_guidance<F>(
    instance: &Instance,
    options: Options,
    start: Instant,
    incumbent: Option<&State>,
    root_bounds: &Bounds,
    goal: SearchGoal,
    scope: SearchScope,
    center: Option<&CenteredNeighborhood>,
    lp_fixed_values: Option<&HashMap<u64, f64>>,
    mut solve_lp: F,
) -> Result<SearchReport>
where
    F: FnMut(&Bounds, f64) -> Result<LpResult>,
{
    let sign = if instance.sense() == Sense::Minimize {
        1.0
    } else {
        -1.0
    };
    let mut open = Frontier::new(instance, root_bounds, center);
    open.push(Node {
        bounds: Bounds::new(),
        lower: f64::NEG_INFINITY,
        depth: 0,
    });
    let mut report = SearchReport {
        goal, scope, root_fixed_variables: root_bounds.len(),
        semantic_radius: center.map(|c| c.max_changes),
        center_blocks: center.map_or(0, |c| c.keep_values.len() + c.unavoidable_changes),
        incumbent_changes: None,
        incumbent: None,
        objective: None,
        best_bound: None,
        relative_gap: None,
        termination: Termination::TimeLimit,
        unresolved_nodes: 1,
        message: None,
        stats: Statistics {
            peak_open_nodes: 1,
            setup_seconds: start.elapsed().as_secs_f64(),
            ..Default::default()
        },
        seed: options.seed,
        minimize: sign > 0.0,
    };
    let mut upper = f64::INFINITY;
    if let Some(state) = incumbent {
        // Validate even at zero budget. A seed is a primal cutoff, never a dual bound.
        let check_start = Instant::now();
        let objective = validate_incumbent(instance, state)?;
        ensure!(root_bounds.iter().all(|(id, (lo, hi))|
            state.entries.get(id).is_some_and(|v| v >= lo && v <= hi)),
            "Incumbent violates root fixings");
        if let Some(center) = center {
            let changes = center.changes(state)?;
            ensure!(changes <= center.max_changes, "Incumbent exceeds semantic radius");
            report.incumbent_changes = Some(changes);
        }
        report.stats.validation_seconds += check_start.elapsed().as_secs_f64();
        upper = sign * objective;
        report.incumbent = Some(state.clone());
        report.objective = Some(objective);
        report.stats.warm_start_accepted = true;
        report.stats.incumbent_updates = 1;
        report.stats.first_feasible_seconds = Some(start.elapsed().as_secs_f64());
    }
    if goal == SearchGoal::FirstFeasible && report.incumbent.is_some() {
        report.termination = Termination::Feasible;
        report.stats.elapsed_seconds = start.elapsed().as_secs_f64();
        return Ok(report);
    }
    // integral LP leaves may close within objective tolerance, not exact arithmetic.
    // retain their actual bound instead of reporting incumbent == bound artificially.
    let mut closed_lower = f64::INFINITY;
    while !open.is_empty() {
        if start.elapsed().as_secs_f64() >= options.time_limit {
            report.termination = Termination::TimeLimit;
            break;
        }
        if options.node_limit.is_some_and(|n| report.stats.nodes >= n) {
            report.termination = Termination::NodeLimit;
            break;
        }
        let mut node = open.pop().unwrap();
        report.stats.nodes += 1;
        report.stats.max_depth = report.stats.max_depth.max(node.depth);
        if node.lower >= upper {
            report.stats.pruned_bound += 1;
            continue;
        }
        if let Some(center) = center {
            match center.propagate(instance, root_bounds, &mut node.bounds) {
                Some(fixed) => report.stats.radius_keep_fixings += fixed as u64,
                None => {
                    report.stats.pruned_radius += 1;
                    continue;
                }
            }
        }
        // Compact LPs have already substituted the immutable exterior. Pass
        // only root-to-node changes; never clone the large exterior per node.
        // The original/full LP test seam continues to receive all restrictions.
        let all_bounds = if root_bounds.is_empty() || lp_fixed_values.is_some() { None } else {
            let mut combined = root_bounds.clone();
            combined.extend(node.bounds.iter().map(|(&id, &bound)| (id, bound)));
            Some(combined)
        };
        let lp_bounds = all_bounds.as_ref().unwrap_or(&node.bounds);
        let remaining = options.time_limit - start.elapsed().as_secs_f64();
        if remaining <= 0.0 {
            open.push(node);
            report.termination = Termination::TimeLimit;
            break;
        }
        let lp_start = Instant::now();
        report.stats.lp_solves += 1;
        let result = solve_lp(lp_bounds, remaining);
        report.stats.lp_seconds += lp_start.elapsed().as_secs_f64();
        let result = match result {
            Ok(result) => result,
            Err(error) => {
                report.termination = if timed_out(&error) { Termination::TimeLimit } else { Termination::LpFailure };
                report.message = Some(format!("{error:#}"));
                open.push(node);
                break;
            }
        };
        // pruning bc infeasible
        match result.status {
            LpStatus::Infeasible => {
                if node.depth == 0 && report.incumbent.is_some() {
                    report.termination = Termination::NumericalFailure;
                    report.message =
                        Some("Root LP is infeasible despite validated incumbent".into());
                    open.push(node);
                    break;
                }
                report.stats.pruned_infeasible += 1;
                continue;
            }
            LpStatus::Optimal => {}
            status => {
                report.termination = if status == LpStatus::Limit {
                    Termination::LpLimit
                } else {
                    Termination::LpFailure
                };
                report.message = Some(format!("Unresolved LP status: {status:?}"));
                open.push(node); // interrupted node might not be infeas
                break;
            }
        }
        let Some(objective) = result.objective.filter(|x| x.is_finite()) else {
            report.termination = Termination::NumericalFailure;
            report.message = Some("Optimal LP did not contain a finite objective".into());
            open.push(node);
            break;
        };
        node.lower = node.lower.max(sign * objective);
        // pruning bc bounds
        if node.lower >= upper {
            report.stats.pruned_bound += 1;
            continue;
        }
        //branching
        let branch_result = if let Some(fixed) = lp_fixed_values {
            branch_residual_variable(instance, root_bounds, &node.bounds, &result.values, fixed)
        } else { branch_variable(instance, lp_bounds, &result.values) };
        let ordinary_branch = match branch_result {
            Ok(branch) => branch,
            Err(error) => {
                report.termination = Termination::NumericalFailure;
                report.message = Some(error.to_string());
                open.push(node);
                break;
            }
        };
        // Every returned free value was checked above. An integral residual
        // point is reconstructed and checked against the original model below.
        let semantic_branch = if ordinary_branch.is_some() {
            center.and_then(|c| c.branch(instance, root_bounds, &node.bounds, &result.values))
        } else { None };
        let branch = semantic_branch.or(ordinary_branch);
        //making children, fixing bounds to fix vars, etc
        if let Some((id, value)) = branch {
            let mut zero = node.clone();
            zero.depth += 1;
            zero.bounds.insert(id, (0.0, 0.0));
            let mut one = node;
            one.depth += 1;
            one.bounds.insert(id, (1.0, 1.0));
            let preferred = if semantic_branch.is_some() {
                report.stats.semantic_branches += 1;
                center.unwrap().keep_values.iter().find(|(var, _)| *var == id).unwrap().1
            } else { u8::from(value >= 0.5) };
            // Plain DFS pops the preferred child last pushed. Centered search
            // ranks KEEP ahead of CHANGE using its committed-distance bound.
            if preferred == 0 {
                open.push(one);
                open.push(zero);
            } else {
                open.push(zero);
                open.push(one);
            }
            report.stats.branches += 1;
            report.stats.peak_open_nodes = report.stats.peak_open_nodes.max(open.len());
            continue;
        }
        //generate ommx state
        let mut entries = lp_fixed_values.cloned().unwrap_or_default();
        entries.extend(result.values.iter().map(|(&id, &x)| (id, x.round())));
        let state = State::from(entries);
        if let Some(center) = center {
            let changes = center.changes(&state)?;
            if changes > center.max_changes {
                // An LP including the radius row cannot legitimately produce
                // this point. Do not turn a numerical/backend error into proof.
                report.termination = Termination::NumericalFailure;
                report.message = Some("Rounded LP solution exceeds semantic radius".into());
                open.push(node);
                break;
            }
        }
        let check_start = Instant::now();
        let checked = instance.evaluate(&state, ATol::new(FEASIBILITY_TOL)?);
        report.stats.validation_seconds += check_start.elapsed().as_secs_f64();
        let candidate = match checked {
            Ok(solution) if solution.feasible() && solution.objective().is_finite() => {
                *solution.objective()
            }
            other => {
                report.termination = Termination::NumericalFailure;
                report.message = Some(match other {
                    Err(e) => format!("original-model validation failed: {e}"),
                    _ => "rounded LP solution is not feasible in the original model".into(),
                });
                open.push(node);
                break;
            }
        };
        let normalized = sign * candidate;
        if normalized < upper {
            upper = normalized;
            report.objective = Some(candidate);
            report.incumbent = Some(state);
            report.incumbent_changes = center.map(|c| c.changes(report.incumbent.as_ref().unwrap()))
                .transpose()?;
            report.stats.incumbent_updates += 1;
            report
                .stats
                .first_feasible_seconds
                .get_or_insert(start.elapsed().as_secs_f64());
        }
        if goal == SearchGoal::FirstFeasible {
            // Preserve an unresolved frontier: no optimality claim, even at an
            // integral root. The validated primal point is all this call needs.
            open.push(node);
            report.termination = Termination::Feasible;
            break;
        }
        let tolerance =
            OBJECTIVE_ABS_TOL + OBJECTIVE_REL_TOL * normalized.abs().max(node.lower.abs());
        if (normalized - node.lower).abs() > tolerance {
            report.termination = Termination::NumericalFailure;
            report.message =
                Some("rounded incumbent and LP bound disagree beyond objective tolerance".into());
            // contradictory bound cannot be reported as a certificate.
            node.lower = f64::NEG_INFINITY;
            open.push(node);
            break;
        }
        closed_lower = closed_lower.min(node.lower);
    }
    if open.is_empty() {
        report.termination = if report.incumbent.is_some() {
            Termination::Optimal
        } else {
            Termination::Infeasible
        };
    }
    let lower = open.lower_bound(closed_lower.min(upper));
    report.best_bound = (goal == SearchGoal::Optimize && lower.is_finite()).then_some(sign * lower);
    report.relative_gap = report
        .objective
        .zip(report.best_bound)
        .map(|(u, l)| (sign * (u - l)).max(0.0) / u.abs().max(1.0));
    report.unresolved_nodes = open.len();
    report.stats.elapsed_seconds = start.elapsed().as_secs_f64();
    Ok(report)
}

/// Check the compact assignment without scanning/copying the fixed exterior at
/// every node. The immutable fixed map was validated when the residual was built.
fn branch_residual_variable(
    instance: &Instance, root: &Bounds, bounds: &Bounds,
    values: &HashMap<u64, f64>, fixed: &HashMap<u64, f64>,
) -> Result<Option<(u64, f64)>> {
    ensure!(values.len() + fixed.len() == instance.decision_variables().len(),
        "LP returned an incomplete residual assignment");
    let mut best: Option<(u64, f64, f64)> = None;
    for (&id, &x) in values {
        ensure!(!fixed.contains_key(&id), "Residual LP returned an eliminated variable {id}");
        let variable = instance.decision_variables().get(&VariableID::from(id))
            .ok_or_else(|| anyhow::anyhow!("Residual LP returned unknown variable {id}"))?;
        let (lo, hi) = bounds.get(&id).or_else(|| root.get(&id)).copied().unwrap_or((0.0, 1.0));
        let lo = lo.max(variable.bound().lower()).max(0.0).ceil();
        let hi = hi.min(variable.bound().upper()).min(1.0).floor();
        ensure!(x.is_finite() && x >= lo - INTEGRAL_TOL && x <= hi + INTEGRAL_TOL,
            "LP value outside current residual binary domain for ID {id}");
        if (x - x.round()).abs() <= INTEGRAL_TOL { continue; }
        ensure!(lo != hi, "Fractional value on a fixed residual variable {id}");
        let score = (x - 0.5).abs();
        if best.is_none_or(|(old_id, _, old_score)|
            score < old_score || (score == old_score && id < old_id)) {
            best = Some((id, x, score));
        }
    }
    Ok(best.map(|(id, x, _)| (id, x)))
}

// ensure LP values return assignments and choose most-fractional values of variables, breaking ties by id.
fn branch_variable(
    instance: &Instance,
    bounds: &Bounds,
    values: &HashMap<u64, f64>,
) -> Result<Option<(u64, f64)>> {
    ensure!(
        values.len() == instance.decision_variables().len(),
        "LP returned an incomplete assignment"
    );
    let mut best: Option<(u64, f64, f64)> = None;
    for (id, variable) in instance.decision_variables() {
        let id = id.into_inner();
        let &x = values
            .get(&id)
            .ok_or_else(|| anyhow::anyhow!("LP omitted variable {id}"))?;
        let (lo, hi) = bounds.get(&id).copied().unwrap_or((0.0, 1.0));
        let lo = lo.max(variable.bound().lower()).max(0.0);
        let hi = hi.min(variable.bound().upper()).min(1.0);
        ensure!(
            x.is_finite() && x >= lo - INTEGRAL_TOL && x <= hi + INTEGRAL_TOL,
            "LP value outside current binary domain for ID {id}"
        );
        if (x - x.round()).abs() <= INTEGRAL_TOL {
            continue;
        }
        ensure!(lo != hi, "fractional value on a fixed variable {id}");
        //picking the most fractional
        let score = (x - 0.5).abs();
        if best.is_none_or(|(old_id, _, old_score)| {
            score < old_score || (score == old_score && id < old_id)
        }) {
            best = Some((id, x, score));
        }
    }
    Ok(best.map(|(id, x, _)| (id, x)))
}

#[cfg(test)]
#[path = "solver_tests/bnb_test.rs"]
mod tests;

#[cfg(test)]
#[path = "solver_tests/bnb_warm_start_test.rs"]
mod warm_start_tests;

#[cfg(test)]
#[path = "solver_tests/bnb_restricted_test.rs"]
mod restricted_tests;
