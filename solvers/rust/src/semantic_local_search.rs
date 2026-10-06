//! Deterministic, feasible-only improvement of a complete binary incumbent.
//!
//! Reuses HeuristicState, effective JobDomains and CandidateEffects. Trial moves
//! touch only their sparse union of ORIGINAL rows, including generic equalities
//! and inequalities. Full OMMX validation runs on input and before accepting each
//! selected move, never for every inner-loop candidate. Non-job values stay fixed.
//!
//! After exhaustive single-job best improvement stalls, an improving blocked start
//! nominates selected contributors to one blocking capacity/conflict row. Only
//! bounded shortlists of anchors, partners and relieving targets are combined.
//! "local_optimum" refers to these configured neighborhoods, not exhaustive 2-opt.
use crate::{
    bnb::{self, FEASIBILITY_TOL, OBJECTIVE_ABS_TOL, OBJECTIVE_REL_TOL},
    constructive::HeuristicState,
    lifted::{LiftedModel, StartCandidate},
};
use anyhow::{Context, Result, ensure};
use ommx::{Equality, Instance, Sense, v1::State};
use serde_json::{Value, json};
use std::{collections::HashMap, time::Instant};

// A small semantic neighborhood, not a Cartesian product of job domains.
const MAX_ANCHORS_PER_JOB: usize = 8;
const MAX_PARTNERS_PER_ANCHOR: usize = 8;
const MAX_TARGETS_PER_PARTNER: usize = 8;

#[derive(Debug, Clone, Copy)]
pub struct LocalSearchConfig {
    /// A two-job transaction counts as one accepted move.
    pub max_moves: usize,
    pub enable_two_job_moves: bool,
}

impl Default for LocalSearchConfig {
    fn default() -> Self {
        Self { max_moves: 100, enable_two_job_moves: true }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalSearchTermination {
    LocalOptimum,
    MoveLimit,
    TimeLimit,
    InvalidOrInfeasibleInput,
    ValidationFailed,
}

impl LocalSearchTermination {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::LocalOptimum => "local_optimum",
            Self::MoveLimit => "move_limit",
            Self::TimeLimit => "time_limit",
            Self::InvalidOrInfeasibleInput => "invalid_or_infeasible_input",
            Self::ValidationFailed => "validation_failed",
        }
    }
}

#[derive(Debug)]
pub struct LocalSearchDiagnostics {
    pub initial_objective: Option<f64>,
    pub final_objective: Option<f64>,
    pub accepted_single_moves: usize,
    pub accepted_two_job_moves: usize,
    /// Singles visited (including objective screening) plus shortlisted pairs
    /// checked. Domain scans to form the partner shortlist are not trial moves.
    pub candidate_moves_checked: usize,
    pub termination: LocalSearchTermination,
    pub elapsed_seconds: f64,
    pub message: Option<String>,
}

impl LocalSearchDiagnostics {
    pub fn to_json(&self) -> Value {
        json!({
            "initial_objective": self.initial_objective,
            "final_objective": self.final_objective,
            "accepted_single_moves": self.accepted_single_moves,
            "accepted_two_job_moves": self.accepted_two_job_moves,
            "candidate_moves_checked": self.candidate_moves_checked,
            "termination": self.termination.as_str(),
            "elapsed_seconds": self.elapsed_seconds,
            "message": self.message,
        })
    }
}

#[derive(Debug)]
pub struct SemanticLocalSearchResult {
    /// Some only for a validated complete feasible assignment. An ineligible
    /// input is never advertised as an incumbent; the caller retains its input.
    pub incumbent: Option<State>,
    pub diagnostics: LocalSearchDiagnostics,
}

type Budget = Option<(Instant, f64)>;

fn expired(budget: Budget) -> bool {
    budget.is_some_and(|(start, seconds)| start.elapsed().as_secs_f64() >= seconds)
}

fn improves(old: f64, new: f64, sign: f64) -> bool {
    let tolerance = OBJECTIVE_ABS_TOL + OBJECTIVE_REL_TOL * old.abs().max(new.abs());
    old.is_finite() && new.is_finite() && sign * (old - new) > tolerance
}

fn row_feasible(lifted: &LiftedModel<'_>, row: usize, activity: f64) -> bool {
    if !activity.is_finite() { return false; }
    let row = &lifted.structure().rows[row];
    match row.equality {
        Equality::EqualToZero => (activity - row.rhs).abs() <= FEASIBILITY_TOL,
        Equality::LessThanOrEqualToZero => activity - row.rhs <= FEASIBILITY_TOL,
    }
}

fn objective_costs(instance: &Instance) -> Result<HashMap<u64, f64>> {
    let mut costs = HashMap::<u64, f64>::new();
    for (id, coefficient) in instance.objective().linear_terms() {
        let coefficient = coefficient.into_inner();
        ensure!(coefficient.is_finite(), "Non-finite local-search objective coefficient");
        *costs.entry(id.into_inner()).or_default() += coefficient;
    }
    ensure!(costs.values().all(|c| c.is_finite()), "Local-search objective coefficient overflow");
    Ok(costs)
}

fn cost_delta(costs: &HashMap<u64, f64>, from: StartCandidate, to: StartCandidate) -> f64 {
    costs.get(&to.variable_id).copied().unwrap_or(0.0)
        - costs.get(&from.variable_id).copied().unwrap_or(0.0)
}

#[derive(Debug, Clone)]
struct Relocation {
    job: i64,
    from: StartCandidate,
    to: StartCandidate,
    objective_delta: f64,
    /// Sorted sparse union of the two original variable incidence lists.
    row_deltas: Vec<(usize, f64)>,
}

impl Relocation {
    fn key(&self) -> (i64, i64, u64) {
        (self.job, self.to.time, self.to.variable_id)
    }

    fn new(
        lifted: &LiftedModel<'_>, job: i64, from: StartCandidate,
        to: StartCandidate, objective_delta: f64,
    ) -> Result<Self> {
        let old = lifted.candidate_effects(from.variable_id).context("Missing old start effects")?;
        let new = lifted.candidate_effects(to.variable_id).context("Missing new start effects")?;
        let rows = lifted.affected_rows_for_move(job, from.time, to.time)
            .context("Local-search relocation is absent from the lifted job")?;
        let row_deltas = rows.into_iter().map(|r|
            (r, new.effect_on_row(r).unwrap_or(0.0) - old.effect_on_row(r).unwrap_or(0.0)))
            .collect();
        Ok(Self { job, from, to, objective_delta, row_deltas })
    }
}

#[derive(Debug)]
struct SearchMove {
    /// One or two changes, sorted by job for deterministic tie-breaking.
    changes: Vec<Relocation>,
    objective_delta: f64,
}

fn consider(best: &mut Option<SearchMove>, candidate: SearchMove, sign: f64) {
    let better = best.as_ref().is_none_or(|old| {
        (sign * candidate.objective_delta).total_cmp(&(sign * old.objective_delta))
            .then_with(|| candidate.changes.iter().map(Relocation::key)
                .cmp(old.changes.iter().map(Relocation::key)))
            .is_lt()
    });
    if better { *best = Some(candidate); }
}

/// Merge one or two sorted incidence lists. No state mutation and no full-model
/// evaluation; reject immediately on the first infeasible affected original row.
fn sparse_feasible(
    state: &HeuristicState, lifted: &LiftedModel<'_>,
    first: &Relocation, second: Option<&Relocation>,
) -> bool {
    let a = first.row_deltas.as_slice();
    let b = second.map_or(&[][..], |m| m.row_deltas.as_slice());
    let (mut i, mut j) = (0, 0);
    while i < a.len() || j < b.len() {
        let (r, delta) = if j == b.len() || (i < a.len() && a[i].0 < b[j].0) {
            let e = a[i]; i += 1; e
        } else if i == a.len() || b[j].0 < a[i].0 {
            let e = b[j]; j += 1; e
        } else {
            let e = (a[i].0, a[i].1 + b[j].1); i += 1; j += 1; e
        };
        if !row_feasible(lifted, r, state.row_activities()[r] + delta) { return false; }
    }
    true
}

/// Exhaustive deterministic best improvement among single-job relocations.
/// Retain only the most attractive blocked anchors per job for the pair phase.
fn single_neighborhood(
    state: &HeuristicState, lifted: &LiftedModel<'_>, costs: &HashMap<u64, f64>,
    objective: f64, sign: f64, collect_anchors: bool, budget: Budget,
    checked: &mut usize,
) -> Result<(Option<SearchMove>, Vec<Relocation>)> {
    let mut best = None;
    let mut anchors = Vec::new();
    for (&job, domain) in lifted.job_domains() {
        if expired(budget) { break; }
        let from = state.selected().get(&job).copied().flatten().context("Unassigned local-search job")?;
        let mut blocked = Vec::<Relocation>::new();
        for &to in &domain.effective_available {
            if expired(budget) { return Ok((best, anchors)); }
            if to == from { continue; }
            *checked += 1;
            let delta = cost_delta(costs, from, to);
            // Safe linear-objective screening before any row work.
            if !delta.is_finite() || !improves(objective, objective + delta, sign) { continue; }
            let movement = Relocation::new(lifted, job, from, to, delta)?;
            if sparse_feasible(state, lifted, &movement, None) {
                consider(&mut best, SearchMove { changes: vec![movement], objective_delta: delta }, sign);
                // A feasible single move takes precedence; pairs will not run.
                anchors.clear();
                blocked.clear();
            } else if collect_anchors && best.is_none() {
                // Only resource/conflict-blocked anchors can nominate partners.
                if blocking_row(state, lifted, &movement).is_none() { continue; }
                blocked.push(movement);
                blocked.sort_by(|a, b| (sign * a.objective_delta).total_cmp(&(sign * b.objective_delta))
                    .then_with(|| a.key().cmp(&b.key())));
                blocked.truncate(MAX_ANCHORS_PER_JOB);
            }
        }
        anchors.extend(blocked);
    }
    Ok((best, anchors))
}

fn blocking_row(
    state: &HeuristicState, lifted: &LiftedModel<'_>, movement: &Relocation,
) -> Option<(usize, f64)> {
    movement.row_deltas.iter().copied().find(|&(r, delta)| {
        (lifted.capacity_view(r).is_some() || lifted.conflict_group(r).is_some())
            && !row_feasible(lifted, r, state.row_activities()[r] + delta)
    })
}

/// Dynamic row -> currently contributing movable jobs, built from selected
/// CandidateEffects. No global all-pairs adjacency or duplicated resource model.
fn row_contributors(
    state: &HeuristicState, lifted: &LiftedModel<'_>, budget: Budget,
) -> Result<Vec<Vec<i64>>> {
    let mut contributors = vec![Vec::new(); lifted.structure().rows.len()];
    for (&job, selection) in state.selected() {
        if expired(budget) { break; }
        let domain = lifted.job_domain(job).context("Missing contributor domain")?;
        if domain.effective_available.len() < 2 { continue; }
        let selected = (*selection).context("Unassigned contributor job")?;
        let effects = lifted.candidate_effects(selected.variable_id).context("Missing contributor effects")?;
        for e in &effects.row_effects {
            if expired(budget) { return Ok(contributors); }
            if e.coefficient > 0.0
                && (lifted.capacity_view(e.row_index).is_some() || lifted.conflict_group(e.row_index).is_some())
            {
                // selected() is a BTreeMap; each list is already in job order.
                contributors[e.row_index].push(job);
            }
        }
    }
    Ok(contributors)
}

fn two_job_neighborhood(
    state: &HeuristicState, lifted: &LiftedModel<'_>, costs: &HashMap<u64, f64>,
    objective: f64, sign: f64, anchors: &[Relocation], budget: Budget,
    checked: &mut usize,
) -> Result<Option<SearchMove>> {
    let contributors = row_contributors(state, lifted, budget)?;
    let mut best = None;
    for anchor in anchors {
        if expired(budget) { return Ok(best); }
        let Some((blocking, anchor_delta)) = blocking_row(state, lifted, anchor) else { continue; };
        // A partner must remove enough CURRENT load from this blocking row.
        // Partners unrelated to the actual bottleneck are never enumerated.
        for &job in contributors[blocking].iter().filter(|&&j| j != anchor.job)
            .take(MAX_PARTNERS_PER_ANCHOR)
        {
            if expired(budget) { return Ok(best); }
            let from = state.selected().get(&job).copied().flatten().context("Unassigned partner job")?;
            let old = lifted.candidate_effects(from.variable_id).context("Missing partner effects")?;
            let old_load = old.effect_on_row(blocking).unwrap_or(0.0);
            let domain = lifted.job_domain(job).context("Missing partner domain")?;
            let mut targets = Vec::<(StartCandidate, f64)>::new();
            for &to in &domain.effective_available {
                if expired(budget) { return Ok(best); }
                if to == from { continue; }
                let delta = cost_delta(costs, from, to);
                let combined = anchor.objective_delta + delta;
                if !delta.is_finite() || !combined.is_finite()
                    || !improves(objective, objective + combined, sign) { continue; }
                let new = lifted.candidate_effects(to.variable_id).context("Missing partner target effects")?;
                let load_delta = new.effect_on_row(blocking).unwrap_or(0.0) - old_load;
                if !row_feasible(lifted, blocking,
                    state.row_activities()[blocking] + (anchor_delta + load_delta)) { continue; }
                targets.push((to, delta));
                targets.sort_by(|a, b| (sign * a.1).total_cmp(&(sign * b.1))
                    .then_with(|| (a.0.time, a.0.variable_id).cmp(&(b.0.time, b.0.variable_id))));
                targets.truncate(MAX_TARGETS_PER_PARTNER);
            }
            for (to, delta) in targets {
                if expired(budget) { return Ok(best); }
                *checked += 1;
                let partner = Relocation::new(lifted, job, from, to, delta)?;
                // Components may each be infeasible; only the COMBINED state is
                // checked or committed, including rows outside the shared resource.
                if sparse_feasible(state, lifted, anchor, Some(&partner)) {
                    let mut changes = vec![anchor.clone(), partner];
                    changes.sort_by_key(|m| m.job);
                    consider(&mut best, SearchMove {
                        changes, objective_delta: anchor.objective_delta + delta,
                    }, sign);
                }
            }
        }
    }
    Ok(best)
}

/// Deterministic move-limited API; no randomness and no wall-clock cutoff.
/// The lifted model must be built from this exact, unchanged Instance.
pub fn improve(
    instance: &Instance, lifted: &LiftedModel<'_>, incumbent: &State,
    config: LocalSearchConfig,
) -> Result<SemanticLocalSearchResult> {
    improve_inner(instance, lifted, incumbent, config, Instant::now(), None)
}

/// Same policy with the existing solver's cooperative Instant-based time budget.
/// Setup and validation are counted; an original-model validation is indivisible.
/// As with any timed search, the stopping point can depend on machine speed.
pub fn improve_with_time_limit(
    instance: &Instance, lifted: &LiftedModel<'_>, incumbent: &State,
    config: LocalSearchConfig, time_limit: f64,
) -> Result<SemanticLocalSearchResult> {
    ensure!(time_limit.is_finite() && time_limit >= 0.0,
        "Local-search time limit must be finite and nonnegative");
    let start = Instant::now();
    improve_inner(instance, lifted, incumbent, config, start, Some((start, time_limit)))
}

fn improve_inner(
    instance: &Instance, lifted: &LiftedModel<'_>, incumbent: &State,
    config: LocalSearchConfig, start: Instant, budget: Budget,
) -> Result<SemanticLocalSearchResult> {
    let mut diagnostics = LocalSearchDiagnostics {
        initial_objective: None, final_objective: None,
        accepted_single_moves: 0, accepted_two_job_moves: 0, candidate_moves_checked: 0,
        termination: LocalSearchTermination::MoveLimit, elapsed_seconds: 0.0, message: None,
    };
    let mut state = match HeuristicState::from_feasible_assignment(instance, lifted, incumbent) {
        Ok(state) => state,
        Err(error) => {
            diagnostics.termination = LocalSearchTermination::InvalidOrInfeasibleInput;
            diagnostics.message = Some(error.to_string());
            diagnostics.elapsed_seconds = start.elapsed().as_secs_f64();
            return Ok(SemanticLocalSearchResult { incumbent: None, diagnostics });
        }
    };
    let mut objective = state.objective();
    diagnostics.initial_objective = Some(objective);
    let sign = if instance.sense() == Sense::Minimize { 1.0 } else { -1.0 };
    let costs = objective_costs(instance)?;

    for _ in 0..config.max_moves {
        if expired(budget) {
            diagnostics.termination = LocalSearchTermination::TimeLimit; break;
        }
        let singles = single_neighborhood(
            &state, lifted, &costs, objective, sign, config.enable_two_job_moves,
            budget, &mut diagnostics.candidate_moves_checked,
        );
        let (mut chosen, anchors) = match singles {
            Ok(result) => result,
            Err(error) => {
                diagnostics.termination = LocalSearchTermination::ValidationFailed;
                diagnostics.message = Some(error.to_string());
                break;
            }
        };
        if !expired(budget) && chosen.is_none() && config.enable_two_job_moves && !anchors.is_empty() {
            match two_job_neighborhood(
                &state, lifted, &costs, objective, sign, &anchors,
                budget, &mut diagnostics.candidate_moves_checked,
            ) {
                Ok(result) => chosen = result,
                Err(error) => {
                    diagnostics.termination = LocalSearchTermination::ValidationFailed;
                    diagnostics.message = Some(error.to_string());
                    break;
                }
            }
        }
        let timed_out = expired(budget);
        let Some(chosen) = chosen else {
            diagnostics.termination = if timed_out {
                LocalSearchTermination::TimeLimit
            } else {
                LocalSearchTermination::LocalOptimum
            };
            break;
        };
        // On a cutoff, still validate/accept the best candidate already found.
        // Discarding a partially scanned pass would lose useful primal progress.
        let changes: Vec<_> = chosen.changes.iter().map(|m| (m.job, m.from, m.to)).collect();
        // Clone only ONCE for the selected move, not for each trial. The previous
        // validated incumbent survives any arithmetic or full-validation failure.
        let mut next = state.clone();
        let validation = next.move_selections(lifted, &changes, chosen.objective_delta)
            .and_then(|()| bnb::validate_incumbent(instance, next.assignment()));
        let next_objective = match validation {
            Ok(value) if improves(objective, value, sign) => value,
            other => {
                diagnostics.termination = LocalSearchTermination::ValidationFailed;
                diagnostics.message = Some(match other {
                    Err(error) => error.to_string(),
                    _ => "Selected move did not improve the original-model objective".into(),
                });
                break;
            }
        };
        state = next;
        objective = next_objective;
        if changes.len() == 1 { diagnostics.accepted_single_moves += 1; }
        else { diagnostics.accepted_two_job_moves += 1; }
        if timed_out || expired(budget) {
            diagnostics.termination = LocalSearchTermination::TimeLimit; break;
        }
        // Always return to the single-job neighborhood after a paired move.
    }

    // This assignment was fully validated on input or immediately before its
    // last acceptance, and has not changed since. Objective is authoritative,
    // not the incrementally accumulated cache. Every acceptance strictly improved
    // it, so an error/cutoff/no-op can never return worse than the original input.
    diagnostics.final_objective = Some(objective);
    diagnostics.elapsed_seconds = start.elapsed().as_secs_f64();
    Ok(SemanticLocalSearchResult { incumbent: Some(state.into_assignment()), diagnostics })
}
