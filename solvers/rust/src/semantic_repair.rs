//! Deterministic semantic repair for a complete constructive job/start assignment.
//!
//! Repair never flips lifted binaries independently. Its only move replaces the
//! selected start of one JobChoice by another candidate in that job's effective
//! JobDomain, so exactly-one ownership and ForbiddenStart exclusions remain
//! preserved by construction. Candidate moves are generated from the currently
//! violated semantic rows in descending severity order and accepted only when they reduce
//! total normalized violation over every row affected by the move.
//!
//! Original OMMX evaluation remains the final feasibility gate. This module does
//! not attempt generic repair of anonymous ChoiceGroups or unlifted variables.

use crate::{
    bnb::FEASIBILITY_TOL,
    classify::{ClassifiedRow, Structure},
    constructive::{ConstructedCandidate, ConstructionDiagnostics, HeuristicState},
    lifted::{LiftedModel, StartCandidate},
};
use anyhow::{Context, Result, ensure};
use ommx::{ATol, Equality, Evaluate, Instance, Sense, v1::State};
use serde_json::{Value, json};
use std::{
    collections::{BTreeSet, HashMap, HashSet},
    time::Instant,
};

const REPAIR_IMPROVEMENT_EPS: f64 = 1.0e-12;

#[derive(Debug, Clone, Copy)]
pub struct RepairConfig {
    /// Hard guard against pathological cycling or very long repair chains.
    /// Every accepted move is strictly improving, but a finite cap is still useful.
    pub max_moves: usize,
}

impl Default for RepairConfig {
    fn default() -> Self {
        Self { max_moves: 500 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RepairTermination {
    AlreadyFeasible,
    Repaired,
    IncompleteConstruction,
    NoSemanticViolation,
    NoMovableContributor,
    NoImprovingMove,
    MoveLimit,
    TimeLimit,
    FinalValidationFailed,
}

impl RepairTermination {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AlreadyFeasible => "already_feasible",
            Self::Repaired => "repaired",
            Self::IncompleteConstruction => "incomplete_construction",
            Self::NoSemanticViolation => "no_semantic_violation",
            Self::NoMovableContributor => "no_movable_contributor",
            Self::NoImprovingMove => "no_improving_move",
            Self::MoveLimit => "move_limit",
            Self::TimeLimit => "time_limit",
            Self::FinalValidationFailed => "final_validation_failed",
        }
    }
}

#[derive(Debug, Clone)]
pub struct AppliedRepairMove {
    pub iteration: usize,
    pub target_row: usize,
    pub target_constraint_id: u64,
    pub job: i64,
    pub from: StartCandidate,
    pub to: StartCandidate,
    pub target_violation_before: f64,
    pub target_violation_after: f64,
    pub normalized_violation_delta: f64,
    pub newly_violated_rows: usize,
    /// Positive means worse in the original optimization sense; negative is better.
    pub objective_damage: f64,
}

#[derive(Debug)]
pub struct RepairDiagnostics {
    pub termination: RepairTermination,
    pub moves_applied: usize,
    pub initial_objective: f64,
    pub final_objective: f64,
    pub initial_total_normalized_violation: f64,
    pub final_total_normalized_violation: f64,
    pub initial_violated_rows: usize,
    pub final_violated_rows: usize,
    pub final_semantic_violations: usize,
    pub final_bounds_feasible: bool,
    pub final_feasible: bool,
    pub moves: Vec<AppliedRepairMove>,
}

impl RepairDiagnostics {
    pub fn to_json(&self) -> Value {
        json!({
            "termination": self.termination.as_str(),
            "moves_applied": self.moves_applied,
            "initial_objective": self.initial_objective,
            "final_objective": self.final_objective,
            "initial_total_normalized_violation": self.initial_total_normalized_violation,
            "final_total_normalized_violation": self.final_total_normalized_violation,
            "initial_violated_rows": self.initial_violated_rows,
            "final_violated_rows": self.final_violated_rows,
            "final_semantic_violations": self.final_semantic_violations,
            "final_bounds_feasible": self.final_bounds_feasible,
            "final_feasible": self.final_feasible,
        })
    }
}

#[derive(Debug)]
pub struct SemanticRepairResult {
    pub state: HeuristicState,
    /// Diagnostics from the pre-repair constructive pass, intentionally preserved.
    pub construction_diagnostics: ConstructionDiagnostics,
    pub diagnostics: RepairDiagnostics,
}

impl SemanticRepairResult {
    pub fn feasible_incumbent(&self) -> Option<&State> {
        self.diagnostics
            .final_feasible
            .then_some(self.state.assignment())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SemanticRole {
    Conflict,
    Cumulative,
    Resource,
    Capacity,
}

impl SemanticRole {
    fn tie_priority(self) -> u8 {
        match self {
            Self::Conflict => 0,
            Self::Cumulative => 1,
            Self::Resource => 2,
            Self::Capacity => 3,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct RowMetric {
    scale: f64,
    role: Option<SemanticRole>,
}

fn violation(equality: Equality, rhs: f64, activity: f64) -> f64 {
    match equality {
        Equality::EqualToZero => (activity - rhs).abs(),
        Equality::LessThanOrEqualToZero => (activity - rhs).max(0.0),
    }
}

fn row_scale(row: &ClassifiedRow) -> f64 {
    let scale = row
        .terms
        .iter()
        .fold(row.rhs.abs(), |s, &(_, a)| s.max(a.abs()));
    if scale == 0.0 { 1.0 } else { scale }
}

fn row_metrics(lifted: &LiftedModel<'_>) -> Vec<RowMetric> {
    let owners: HashSet<_> = lifted
        .jobs()
        .values()
        .map(|job| job.choice_group_id())
        .collect();
    lifted
        .structure()
        .rows
        .iter()
        .enumerate()
        .map(|(r, row)| {
            // Each canonical row has one role, even if resource views overlap.
            let role = if owners.contains(&r) {
                None
            } else if lifted.conflict_group(r).is_some() {
                Some(SemanticRole::Conflict)
            } else if lifted.cumulative_checkpoint(r).is_some() {
                Some(SemanticRole::Cumulative)
            } else if lifted.resource_slot(r).is_some() {
                Some(SemanticRole::Resource)
            } else if lifted.capacity_view(r).is_some() {
                Some(SemanticRole::Capacity)
            } else {
                None
            };
            RowMetric {
                scale: row_scale(row),
                role,
            }
        })
        .collect()
}

fn counted_violation(raw: f64) -> f64 {
    if raw > FEASIBILITY_TOL { raw } else { 0.0 }
}

fn violation_summary(
    state: &HeuristicState,
    structure: &Structure,
    metrics: &[RowMetric],
) -> (usize, f64) {
    let mut count = 0;
    let mut normalized_total = 0.0;
    for (r, row) in structure.rows.iter().enumerate() {
        let raw = violation(row.equality, row.rhs, state.row_activities()[r]);
        if raw > FEASIBILITY_TOL {
            count += 1;
            normalized_total += raw / metrics[r].scale;
        }
    }
    (count, normalized_total)
}

fn semantic_violation_count(
    state: &HeuristicState,
    lifted: &LiftedModel<'_>,
    metrics: &[RowMetric],
) -> usize {
    lifted
        .structure()
        .rows
        .iter()
        .enumerate()
        .filter(|(r, row)| {
            metrics[*r].role.is_some()
                && violation(row.equality, row.rhs, state.row_activities()[*r]) > FEASIBILITY_TOL
        })
        .count()
}

/// Try the worst bottleneck first, but do not stop at an immovable one.
fn target_semantic_rows(
    state: &HeuristicState,
    lifted: &LiftedModel<'_>,
    metrics: &[RowMetric],
) -> Vec<usize> {
    let mut targets = Vec::new();
    for (r, row) in lifted.structure().rows.iter().enumerate() {
        let Some(role) = metrics[r].role else {
            continue;
        };
        let raw = violation(row.equality, row.rhs, state.row_activities()[r]);
        if raw > FEASIBILITY_TOL {
            targets.push((r, role, raw / metrics[r].scale));
        }
    }
    targets.sort_by(|a, b| {
        b.2.total_cmp(&a.2)
            .then_with(|| a.1.tie_priority().cmp(&b.1.tie_priority()))
            .then_with(|| a.0.cmp(&b.0))
    });
    targets.into_iter().map(|(r, _, _)| r).collect()
}

// Cooperative budget: setup and final validation are always completed, and a
// single scoring operation cannot be interrupted. No wall-clock calls without a budget.
fn expired(budget: Option<(Instant, f64)>) -> bool {
    budget.is_some_and(|(start, seconds)| start.elapsed().as_secs_f64() >= seconds)
}

fn objective_costs(instance: &Instance) -> Result<HashMap<u64, f64>> {
    ensure!(
        instance.objective().as_linear().is_some(),
        "Semantic repair requires a linear objective"
    );
    let mut costs = HashMap::<u64, f64>::new();
    for (id, coefficient) in instance.objective().linear_terms() {
        let coefficient = coefficient.into_inner();
        ensure!(coefficient.is_finite(), "Non-finite objective coefficient");
        *costs.entry(id.into_inner()).or_default() += coefficient;
    }
    ensure!(
        costs.values().all(|c| c.is_finite()),
        "Objective coefficient accumulation overflow"
    );
    Ok(costs)
}

/// Effective lifted start -> owning job. This deliberately excludes forbidden and
/// bounds-infeasible starts, matching the domain from which repair moves are drawn.
fn effective_candidate_jobs(lifted: &LiftedModel<'_>) -> HashMap<u64, i64> {
    lifted
        .job_domains()
        .values()
        .flat_map(|domain| {
            domain
                .effective_available
                .iter()
                .map(move |candidate| (candidate.variable_id, domain.job))
        })
        .collect()
}

fn selected_contributing_jobs(
    state: &HeuristicState,
    lifted: &LiftedModel<'_>,
    row: usize,
    candidate_jobs: &HashMap<u64, i64>,
) -> BTreeSet<i64> {
    let mut jobs = BTreeSet::new();
    for &(variable_id, _) in &lifted.structure().rows[row].terms {
        let Some(&job) = candidate_jobs.get(&variable_id) else {
            continue;
        };
        if state
            .selected()
            .get(&job)
            .copied()
            .flatten()
            .is_some_and(|selected| selected.variable_id == variable_id)
        {
            jobs.insert(job);
        }
    }
    jobs
}

#[derive(Debug, Clone, Copy)]
struct MoveScore {
    normalized_violation_delta: f64,
    target_normalized_violation_after: f64,
    newly_violated_rows: usize,
    objective_damage: f64,
}

impl MoveScore {
    fn compare(self, other: Self) -> std::cmp::Ordering {
        self.normalized_violation_delta
            .total_cmp(&other.normalized_violation_delta)
            .then_with(|| self.newly_violated_rows.cmp(&other.newly_violated_rows))
            .then_with(|| {
                self.target_normalized_violation_after
                    .total_cmp(&other.target_normalized_violation_after)
            })
            .then_with(|| self.objective_damage.total_cmp(&other.objective_damage))
    }
}

#[derive(Debug, Clone, Copy)]
struct ScoredMove {
    job: i64,
    from: StartCandidate,
    to: StartCandidate,
    objective_delta: f64,
    score: MoveScore,
    target_violation_before: f64,
    target_violation_after: f64,
}

fn score_move(
    state: &HeuristicState,
    lifted: &LiftedModel<'_>,
    metrics: &[RowMetric],
    costs: &HashMap<u64, f64>,
    objective_sign: f64,
    target_row: usize,
    job: i64,
    from: StartCandidate,
    to: StartCandidate,
) -> Result<ScoredMove> {
    let from_effects = lifted
        .candidate_effects(from.variable_id)
        .context("Missing source candidate effects during repair scoring")?;
    let to_effects = lifted
        .candidate_effects(to.variable_id)
        .context("Missing target candidate effects during repair scoring")?;
    let affected = lifted
        .affected_rows_for_move(job, from.time, to.time)
        .context("Repair move candidates are absent from the lifted job")?;

    let mut normalized_delta = 0.0;
    let mut newly_violated_rows = 0;
    let mut target_after = state.row_activities()[target_row];

    for r in affected {
        let row = &lifted.structure().rows[r];
        let old_activity = state.row_activities()[r];
        let activity_delta = to_effects.effect_on_row(r).unwrap_or(0.0)
            - from_effects.effect_on_row(r).unwrap_or(0.0);
        let new_activity = old_activity + activity_delta;
        ensure!(
            new_activity.is_finite(),
            "Repair score row activity overflow"
        );

        let old_raw = violation(row.equality, row.rhs, old_activity);
        let new_raw = violation(row.equality, row.rhs, new_activity);
        normalized_delta +=
            (counted_violation(new_raw) - counted_violation(old_raw)) / metrics[r].scale;
        if old_raw <= FEASIBILITY_TOL && new_raw > FEASIBILITY_TOL {
            newly_violated_rows += 1;
        }
        if r == target_row {
            target_after = new_activity;
        }
    }

    let target = &lifted.structure().rows[target_row];
    let target_violation_before = violation(
        target.equality,
        target.rhs,
        state.row_activities()[target_row],
    );
    let target_violation_after = violation(target.equality, target.rhs, target_after);

    let objective_delta = costs.get(&to.variable_id).copied().unwrap_or(0.0)
        - costs.get(&from.variable_id).copied().unwrap_or(0.0);
    let objective_damage = objective_sign * objective_delta;

    ensure!(
        normalized_delta.is_finite() && objective_delta.is_finite() && objective_damage.is_finite(),
        "Non-finite repair move score"
    );

    Ok(ScoredMove {
        job,
        from,
        to,
        objective_delta,
        score: MoveScore {
            normalized_violation_delta: normalized_delta,
            target_normalized_violation_after: target_violation_after / metrics[target_row].scale,
            newly_violated_rows,
            objective_damage,
        },
        target_violation_before,
        target_violation_after,
    })
}

fn better_move(candidate: ScoredMove, incumbent: ScoredMove) -> bool {
    match candidate.score.compare(incumbent.score) {
        std::cmp::Ordering::Less => true,
        std::cmp::Ordering::Greater => false,
        std::cmp::Ordering::Equal => {
            // Final deterministic tie-break independent of hash/map iteration order.
            (candidate.job, candidate.to.time, candidate.to.variable_id)
                < (incumbent.job, incumbent.to.time, incumbent.to.variable_id)
        }
    }
}

fn best_repair_move(
    state: &HeuristicState,
    lifted: &LiftedModel<'_>,
    metrics: &[RowMetric],
    costs: &HashMap<u64, f64>,
    objective_sign: f64,
    target_row: usize,
    candidate_jobs: &HashMap<u64, i64>,
    budget: Option<(Instant, f64)>,
) -> Result<(Option<ScoredMove>, bool)> {
    let contributors = selected_contributing_jobs(state, lifted, target_row, candidate_jobs);
    if contributors.is_empty() {
        return Ok((None, false));
    }

    let mut best: Option<ScoredMove> = None;
    let mut had_alternative = false;
    for job in contributors {
        let Some(from) = state.selected().get(&job).copied().flatten() else {
            continue;
        };
        let domain = lifted
            .job_domain(job)
            .context("Missing repair job domain")?;
        for &to in &domain.effective_available {
            if expired(budget) {
                return Ok((best, had_alternative));
            }
            if to == from {
                continue;
            }
            had_alternative = true;
            let scored = score_move(
                state,
                lifted,
                metrics,
                costs,
                objective_sign,
                target_row,
                job,
                from,
                to,
            )?;
            // A move generated for one semantic bottleneck must actually relieve
            // that bottleneck. Global violation reduction is checked separately.
            if scored.target_violation_after
                >= scored.target_violation_before - REPAIR_IMPROVEMENT_EPS
            {
                continue;
            }
            if best.is_none_or(|old| better_move(scored, old)) {
                best = Some(scored);
            }
        }
    }
    Ok((best, had_alternative))
}

/// Repair a constructed candidate by moving lifted jobs between effective starts.
///
/// The input is consumed because the returned state may differ from the original
/// construction while its ConstructionDiagnostics intentionally describe the
/// pre-repair candidate. Callers should use RepairDiagnostics after this point.
pub fn repair(
    instance: &Instance,
    lifted: &LiftedModel<'_>,
    candidate: ConstructedCandidate,
    config: RepairConfig,
) -> Result<SemanticRepairResult> {
    repair_inner(instance, lifted, candidate, config, None)
}

/// Budgeted variant used by solve(); the original repair API stays deterministic
/// and bounded by max_moves alone. Final original-model validation always runs.
pub fn repair_with_time_limit(
    instance: &Instance,
    lifted: &LiftedModel<'_>,
    candidate: ConstructedCandidate,
    config: RepairConfig,
    time_limit: f64,
) -> Result<SemanticRepairResult> {
    ensure!(
        time_limit.is_finite() && time_limit >= 0.0,
        "Repair time limit must be finite and nonnegative"
    );
    repair_inner(
        instance,
        lifted,
        candidate,
        config,
        Some((Instant::now(), time_limit)),
    )
}

/// Re-run the same monotone semantic repair on an existing complete
/// HeuristicState, e.g. after ejection-chain repair has changed the center.
pub fn repair_state_with_time_limit(
    instance: &Instance,
    lifted: &LiftedModel<'_>,
    state: &mut HeuristicState,
    config: RepairConfig,
    time_limit: f64,
) -> Result<RepairDiagnostics> {
    ensure!(
        time_limit.is_finite() && time_limit >= 0.0,
        "Repair time limit must be finite and nonnegative"
    );

    let complete = state.selected().values().all(|selected| selected.is_some());

    repair_state_inner(
        instance,
        lifted,
        state,
        config,
        complete,
        false,
        Some((Instant::now(), time_limit)),
    )
}

fn repair_inner(
    instance: &Instance,
    lifted: &LiftedModel<'_>,
    candidate: ConstructedCandidate,
    config: RepairConfig,
    budget: Option<(Instant, f64)>,
) -> Result<SemanticRepairResult> {
    let ConstructedCandidate {
        mut state,
        diagnostics: construction_diagnostics,
    } = candidate;

    let diagnostics = repair_state_inner(
        instance,
        lifted,
        &mut state,
        config,
        construction_diagnostics.complete,
        construction_diagnostics.initially_feasible,
        budget,
    )?;

    Ok(SemanticRepairResult {
        state,
        construction_diagnostics,
        diagnostics,
    })
}

fn repair_state_inner(
    instance: &Instance,
    lifted: &LiftedModel<'_>,
    state: &mut HeuristicState,
    config: RepairConfig,
    complete: bool,
    initially_feasible: bool,
    budget: Option<(Instant, f64)>,
) -> Result<RepairDiagnostics> {
    ensure!(
        instance.removed_constraints().is_empty(),
        "Semantic repair requires an untransformed model"
    );

    let metrics = row_metrics(lifted);
    let costs = objective_costs(instance)?;
    let objective_sign = if instance.sense() == Sense::Minimize {
        1.0
    } else {
        -1.0
    };
    let candidate_jobs = effective_candidate_jobs(lifted);

    let (initial_violated_rows, initial_total_normalized_violation) =
        violation_summary(state, lifted.structure(), &metrics);

    ensure!(
        initial_total_normalized_violation.is_finite(),
        "Initial repair violation overflow"
    );

    let initial_objective = state.objective();
    let mut moves = Vec::new();

    let mut termination = if initially_feasible {
        RepairTermination::AlreadyFeasible
    } else if !complete {
        RepairTermination::IncompleteConstruction
    } else {
        RepairTermination::MoveLimit
    };

    if complete && !initially_feasible {
        'repair: for iteration in 0..config.max_moves {
            let targets = target_semantic_rows(state, lifted, &metrics);

            if targets.is_empty() {
                termination =
                    if violation_summary(state, lifted.structure(), &metrics).0 == 0 {
                        RepairTermination::FinalValidationFailed
                    } else {
                        RepairTermination::NoSemanticViolation
                    };
                break;
            }

            if expired(budget) {
                termination = RepairTermination::TimeLimit;
                break;
            }

            let mut chosen = None;
            let mut any_alternative = false;

            for target_row in targets {
                if expired(budget) {
                    termination = RepairTermination::TimeLimit;
                    break 'repair;
                }

                let (best, had_alternative) = best_repair_move(
                    state,
                    lifted,
                    &metrics,
                    &costs,
                    objective_sign,
                    target_row,
                    &candidate_jobs,
                    budget,
                )?;

                any_alternative |= had_alternative;

                if expired(budget) {
                    termination = RepairTermination::TimeLimit;
                    break 'repair;
                }

                if let Some(best) = best {
                    if best.score.normalized_violation_delta
                        < -REPAIR_IMPROVEMENT_EPS
                    {
                        chosen = Some((target_row, best));
                        break;
                    }
                }
            }

            let Some((target_row, best)) = chosen else {
                termination = if any_alternative {
                    RepairTermination::NoImprovingMove
                } else {
                    RepairTermination::NoMovableContributor
                };
                break;
            };

            state.move_selection(
                lifted,
                best.job,
                best.from,
                best.to,
                best.objective_delta,
            )?;

            moves.push(AppliedRepairMove {
                iteration,
                target_row,
                target_constraint_id:
                    lifted.structure().rows[target_row].constraint_id,
                job: best.job,
                from: best.from,
                to: best.to,
                target_violation_before: best.target_violation_before,
                target_violation_after: best.target_violation_after,
                normalized_violation_delta:
                    best.score.normalized_violation_delta,
                newly_violated_rows: best.score.newly_violated_rows,
                objective_damage: best.score.objective_damage,
            });
        }
    }

    // Authoritative original-model validation.
    let checked =
        instance.evaluate(state.assignment(), ATol::new(FEASIBILITY_TOL)?)?;

    ensure!(
        checked.objective().is_finite(),
        "Non-finite repaired objective"
    );

    let final_feasible = checked.feasible();
    let final_bounds_feasible = checked.feasible_decision_variables();

    let (final_violated_rows, final_total_normalized_violation) =
        violation_summary(state, lifted.structure(), &metrics);

    let final_semantic_violations =
        semantic_violation_count(state, lifted, &metrics);

    ensure!(
        final_total_normalized_violation.is_finite(),
        "Final repair violation overflow"
    );

    termination = if final_feasible {
        if moves.is_empty() {
            RepairTermination::AlreadyFeasible
        } else {
            RepairTermination::Repaired
        }
    } else if final_violated_rows == 0
        || matches!(termination, RepairTermination::AlreadyFeasible)
    {
        RepairTermination::FinalValidationFailed
    } else {
        termination
    };

    Ok(RepairDiagnostics {
        termination,
        moves_applied: moves.len(),
        initial_objective,
        final_objective: *checked.objective(),
        initial_total_normalized_violation,
        final_total_normalized_violation,
        initial_violated_rows,
        final_violated_rows,
        final_semantic_violations,
        final_bounds_feasible,
        final_feasible,
        moves,
    })
}

#[cfg(test)]
#[path = "solver_tests/semantic_repair_test.rs"]
mod tests;
