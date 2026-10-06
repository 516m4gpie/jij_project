// defines several supporting enums and structs for configs, stats, reporting, termination status, node structure.
// then it's just a regular dfs bnb (search function)
use crate::lp::{Bounds, LpRelaxation, LpResult, LpStatus};
use anyhow::{Result, ensure};
use ommx::{ATol, Evaluate, Instance, Kind, Sense, VariableID, v1::State};
use serde_json::{Value, json};
use std::{collections::HashMap, time::Instant};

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
    pub incumbent_updates: u64,
    pub warm_start_accepted: bool,
    pub max_depth: usize,
    pub peak_open_nodes: usize,
    pub first_feasible_seconds: Option<f64>,
    pub setup_seconds: f64,
    pub lp_seconds: f64,
    pub validation_seconds: f64,
    pub elapsed_seconds: f64,
}

//FINAL OUTPUT
#[derive(Debug)]
pub struct SearchReport {
    pub goal: SearchGoal,
    pub scope: SearchScope,
    pub root_fixed_variables: usize,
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
            "bound_provenance": if self.goal == SearchGoal::FirstFeasible {
                "not exported by feasibility search"
            } else { "optimal LP relaxations over the search frontier in bound_scope" },
            "unresolved_nodes": self.unresolved_nodes, "message": self.message,
            "nodes": s.nodes, "lp_solves": s.lp_solves, "branches": s.branches,
            "pruned_infeasible": s.pruned_infeasible, "pruned_bound": s.pruned_bound,
            "incumbent_updates": s.incumbent_updates, "max_depth": s.max_depth,
            "warm_start_accepted": s.warm_start_accepted,
            "peak_open_nodes": s.peak_open_nodes,
            "first_feasible_seconds": s.first_feasible_seconds,
            "setup_seconds": s.setup_seconds, "lp_seconds": s.lp_seconds,
            "validation_seconds": s.validation_seconds, "elapsed_seconds": s.elapsed_seconds,
            "seed": self.seed, "deterministic": true,
            "integrality_tolerance": INTEGRAL_TOL, "feasibility_tolerance": FEASIBILITY_TOL,
            "objective_absolute_tolerance": OBJECTIVE_ABS_TOL,
            "objective_relative_tolerance": OBJECTIVE_REL_TOL,
            "custom_propagation": false
        })
    }
}
//TREE NODE STRUCTURE
#[derive(Debug, Clone)]
struct Node {
    // every ancestor fixing, never just the most recent branch.
    bounds: Bounds,
    // minimize sign*objective, so the search logic is identical for both senses. everything is a min problem
    lower: f64,
    depth: usize,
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
    lp: Option<LpRelaxation>,
}

impl<'a> RestrictedSearch<'a> {
    pub fn new(instance: &'a Instance) -> Result<Self> {
        validate_input(instance, Options { time_limit: 0.0, node_limit: None, seed: 0 })?;
        Ok(Self { instance, lp: None })
    }

    pub fn solve(
        &mut self, options: Options, fixings: &Bounds, goal: SearchGoal,
    ) -> Result<SearchReport> {
        let start = Instant::now();
        ensure!(options.time_limit.is_finite() && options.time_limit >= 0.0,
            "Time limit must be finite and nonnegative");
        validate_root_fixings(self.instance, fixings)?;
        let instance = self.instance;
        let lp = &mut self.lp;
        search_with_root_bounds(instance, options, start, None, fixings, goal,
            SearchScope::RootRestricted, |bounds, remaining| {
                if lp.is_none() { *lp = Some(LpRelaxation::new(instance)?); }
                let remaining = remaining.min(options.time_limit - start.elapsed().as_secs_f64());
                lp.as_mut().unwrap().solve(bounds, remaining.max(0.0))
            })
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

fn validate_root_fixings(instance: &Instance, fixings: &Bounds) -> Result<()> {
    for (&id, &(lower, upper)) in fixings {
        ensure!(lower.is_finite() && lower == upper && (lower == 0.0 || lower == 1.0),
            "Root fixing for variable {id} must be exactly (0,0) or (1,1)");
        let variable = instance.decision_variables().get(&VariableID::from(id))
            .ok_or_else(|| anyhow::anyhow!("Unknown root-fixing variable {id}"))?;
        ensure!(lower >= variable.bound().lower() && lower <= variable.bound().upper(),
            "Root fixing violates original bounds for variable {id}");
    }
    Ok(())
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
    ensure!(
        instance
            .decision_variables()
            .values()
            .all(|v| v.kind() == Kind::Binary && v.substituted_value().is_none()),
        "B0 supports unsubstituted binary variables only"
    );
    for f in std::iter::once(instance.objective())
        .chain(instance.constraints().values().map(|c| &c.function))
    {
        ensure!(
            f.as_linear().is_some(),
            "B0 supports linear expressions only"
        );
        ensure!(
            f.constant_term().is_finite()
                && f.linear_terms().all(|(_, c)| c.into_inner().is_finite()),
            "Non-finite model coefficient"
        );
    }
    Ok(())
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
    let mut open = vec![Node {
        bounds: root_bounds.clone(),
        lower: f64::NEG_INFINITY,
        depth: 0,
    }];
    let mut report = SearchReport {
        goal, scope, root_fixed_variables: root_bounds.len(),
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
        // extension point: scope-safe propagation goes here, exporting ALL deductions
        // in node.bounds. B0 deliberately has no custom presolve or classification.
        let remaining = options.time_limit - start.elapsed().as_secs_f64();
        if remaining <= 0.0 {
            open.push(node);
            report.termination = Termination::TimeLimit;
            break;
        }
        let lp_start = Instant::now();
        report.stats.lp_solves += 1;
        let result = solve_lp(&node.bounds, remaining);
        report.stats.lp_seconds += lp_start.elapsed().as_secs_f64();
        let result = match result {
            Ok(result) => result,
            Err(error) => {
                report.termination = Termination::LpFailure;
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
        let branch = match branch_variable(instance, &node.bounds, &result.values) {
            Ok(branch) => branch,
            Err(error) => {
                report.termination = Termination::NumericalFailure;
                report.message = Some(error.to_string());
                open.push(node);
                break;
            }
        };
        //making children, fixing bounds to fix vars, etc
        if let Some((id, value)) = branch {
            let mut zero = node.clone();
            zero.depth += 1;
            zero.bounds.insert(id, (0.0, 0.0));
            let mut one = node;
            one.depth += 1;
            one.bounds.insert(id, (1.0, 1.0));
            // push the nearest to int child second (bc we pop the last one, so we start the new branch from ones closer to int).
            if value < 0.5 {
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
        let state = State::from(
            result
                .values
                .iter()
                .map(|(&id, &x)| (id, x.round()))
                .collect::<HashMap<_, _>>(),
        );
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
    let lower = open
        .iter()
        .map(|n| n.lower)
        .fold(closed_lower.min(upper), f64::min);
    report.best_bound = (goal == SearchGoal::Optimize && lower.is_finite()).then_some(sign * lower);
    report.relative_gap = report
        .objective
        .zip(report.best_bound)
        .map(|(u, l)| (sign * (u - l)).max(0.0) / u.abs().max(1.0));
    report.unresolved_nodes = open.len();
    report.stats.elapsed_seconds = start.elapsed().as_secs_f64();
    Ok(report)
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
