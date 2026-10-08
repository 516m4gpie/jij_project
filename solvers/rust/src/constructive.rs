//! One deterministic job/start construction pass over the lifted semantic views.
//!
//! JobDomain supplies availability, ChoiceGroup supplies ownership, and borrowed
//! CandidateEffects supply sparse algebra. Overlapping resource views share one
//! activity/penalty per canonical row. No repair, randomness or dynamic ordering.

use crate::{
    bnb::FEASIBILITY_TOL,
    classify::Structure,
    lifted::{
        CandidateEffects, ChoiceGroup, ConflictGroupId, CumulativeCheckpoint, JobChoice, JobDomain,
        LiftedModel, ResourceSlot, StartCandidate,
    },
};
use anyhow::{Context, Result, ensure};
use ommx::{ATol, Equality, Evaluate, Instance, Kind, Sense, v1::State};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

#[path = "dynamic_constructive.rs"]
pub mod dynamic;

/// Mutable selections and activities; none of the lifted objects are mutated.
#[derive(Debug, Clone)]
pub struct HeuristicState {
    selected: BTreeMap<i64, Option<StartCandidate>>,
    values: State,
    /// Original objective sense, including constant and unlifted contributions.
    objective: f64,
    /// a*x (not a*x-rhs), indexed once by Structure row, never by resource view.
    activities: Vec<f64>,
}

impl HeuristicState {
    /// Load a complete feasible incumbent from any solver stage into the same
    /// semantic state used by construction/repair. The lift must describe this
    /// exact, unchanged Instance. Unlifted assignment values are preserved.
    pub fn from_feasible_assignment(
        instance: &Instance,
        lifted: &LiftedModel<'_>,
        assignment: &State,
    ) -> Result<Self> {
        ensure!(
            instance.removed_constraints().is_empty()
                && instance.objective().as_linear().is_some()
                && instance.constraints().values().all(|c| c.function.as_linear().is_some())
                && instance.decision_variables().values().all(|v|
                    v.kind() == Kind::Binary && v.substituted_value().is_none()),
            "Semantic incumbent requires an untransformed binary linear model"
        );
        let objective = crate::bnb::validate_incumbent(instance, assignment)?;
        let mut selected = BTreeMap::new();
        for (&job, choice) in lifted.jobs() {
            let domain = lifted.job_domain(job).context("Missing incumbent job domain")?;
            let mut chosen = choice.variable_ids.iter().copied()
                .filter(|id| assignment.entries.get(id).copied() == Some(1.0));
            let id = chosen.next().context("Incumbent has an unassigned lifted job")?;
            ensure!(chosen.next().is_none(), "Incumbent selects multiple starts for job {job}");
            let start = domain.effective_available.iter().find(|c| c.variable_id == id)
                .context("Incumbent selection is outside the effective job domain")?;
            selected.insert(job, Some(*start));
        }
        let mut activities = Vec::with_capacity(lifted.structure().rows.len());
        for row in &lifted.structure().rows {
            let mut activity = 0.0;
            for &(id, coefficient) in &row.terms {
                activity += coefficient * assignment.entries.get(&id)
                    .context("Lifted row contains a variable absent from the incumbent")?;
            }
            ensure!(activity.is_finite()
                && violation(row.equality, row.rhs, activity) <= FEASIBILITY_TOL,
                "Lifted row activities disagree with original-model feasibility");
            activities.push(activity);
        }
        Ok(Self { selected, values: assignment.clone(), objective, activities })
    }

    pub fn selected(&self) -> &BTreeMap<i64, Option<StartCandidate>> {
        &self.selected
    }
    pub fn assignment(&self) -> &State {
        &self.values
    }
    pub fn into_assignment(self) -> State {
        self.values
    }
    pub fn objective(&self) -> f64 {
        self.objective
    }
    pub fn row_activities(&self) -> &[f64] {
        &self.activities
    }
    pub fn row_violation(&self, structure: &Structure, row: usize) -> f64 {
        violation(
            structure.rows[row].equality,
            structure.rows[row].rhs,
            self.activities[row],
        )
    }
    /// Signed rhs-a*x; for an equality this is a residual, not usable capacity.
    pub fn row_slack(&self, structure: &Structure, row: usize) -> f64 {
        structure.rows[row].rhs - self.activities[row]
    }
    /// Occupancy of a verified scaled at-most-one row. Derived from the single
    /// canonical activity, so conflict/resource caches cannot drift separately.
    pub fn conflict_occupancy(
        &self,
        lifted: &LiftedModel<'_>,
        group: ConflictGroupId,
    ) -> Option<f64> {
        let group = lifted.conflict_group(group)?;
        let rhs = lifted.structure().rows[group.row_index].rhs;
        Some(self.activities[group.row_index] / rhs)
    }

    fn conflict_blocked(&self, lifted: &LiftedModel<'_>, variable_id: u64) -> bool {
        // Every ConflictGroup coefficient is positive and equal to its RHS.
        // Any positive canonical activity means at least one selected member.
        lifted
            .conflict_group_ids_for_variable(variable_id)
            .iter()
            .any(|&row| self.activities[row] > 0.0)
    }

    fn select(&mut self, job: &PreparedJob<'_>, candidate: &PreparedCandidate<'_>) -> Result<()> {
        let job_id = job.choice.job;
        ensure!(
            self.selected[&job_id].is_none(),
            "Job {job_id} is already assigned"
        );
        ensure!(
            job.owner.contains(candidate.start.variable_id)
                && job.domain.candidate(candidate.start.time) == Some(&candidate.start)
                && candidate.effects.variable_id == candidate.start.variable_id,
            "Candidate does not belong to this job's effective domain"
        );
        ensure!(
            self.values.entries[&candidate.start.variable_id] == 0.0,
            "Candidate binary was already selected"
        );
        let next_objective = self.objective + candidate.cost;
        ensure!(
            next_objective.is_finite(),
            "Objective accumulation overflow"
        );
        // Check before mutation so failure cannot leave a partially updated state.
        ensure!(
            candidate
                .effects
                .row_effects
                .iter()
                .all(|effect| (self.activities[effect.row_index] + effect.coefficient).is_finite()),
            "Row activity accumulation overflow"
        );
        self.values.entries.insert(candidate.start.variable_id, 1.0);
        self.selected.insert(job_id, Some(candidate.start));
        self.objective = next_objective;
        for effect in &candidate.effects.row_effects {
            self.activities[effect.row_index] += effect.coefficient;
        }
        Ok(())
    }

    /// Compatibility entry point for single-job semantic repair.
    pub(crate) fn move_selection(
        &mut self,
        lifted: &LiftedModel<'_>,
        job_id: i64,
        from: StartCandidate,
        to: StartCandidate,
        objective_delta: f64,
    ) -> Result<()> {
        self.move_selections(lifted, &[(job_id, from, to)], objective_delta)
    }

    /// Commit distinct-job relocations as ONE transaction (including a chain).
    /// This checks structural/arithmetic invariants, not row feasibility: repair
    /// may be infeasible, whereas local search checks the combined move first.
    pub(crate) fn move_selections(
        &mut self,
        lifted: &LiftedModel<'_>,
        moves: &[(i64, StartCandidate, StartCandidate)],
        objective_delta: f64,
    ) -> Result<()> {
        ensure!(!moves.is_empty(), "Expected at least one semantic relocation");
        let mut moved_jobs = BTreeSet::new();
        ensure!(moves.iter().all(|movement| moved_jobs.insert(movement.0)),
            "Semantic transaction must involve distinct jobs");
        let mut deltas = BTreeMap::<usize, f64>::new();
        for &(job_id, from, to) in moves {
            ensure!(from != to, "Semantic move must change the selected start");
            ensure!(
                self.selected.get(&job_id).copied().flatten() == Some(from),
                "Semantic move source is not the current selection for job {job_id}"
            );
            let domain = lifted
                .job_domain(job_id)
                .context("Missing semantic job domain")?;
            ensure!(
                domain.candidate(from.time) == Some(&from) && domain.candidate(to.time) == Some(&to),
                "Semantic move source or target is outside the effective job domain"
            );

            let owner = lifted
                .choice_group_for_job(job_id)
                .context("Missing semantic job owner")?;
            ensure!(
                owner.contains(from.variable_id) && owner.contains(to.variable_id),
                "Semantic move candidates do not share the selected job owner"
            );

            let from_effects = lifted
                .candidate_effects(from.variable_id)
                .context("Missing source candidate effects")?;
            let to_effects = lifted
                .candidate_effects(to.variable_id)
                .context("Missing target candidate effects")?;
            ensure!(
                self.values.entries.get(&from.variable_id).copied() == Some(1.0)
                    && self.values.entries.get(&to.variable_id).copied() == Some(0.0),
                "Semantic move binaries are inconsistent with the selected job state"
            );

            let affected = lifted
                .affected_rows_for_move(job_id, from.time, to.time)
                .context("Semantic move candidates are absent from the lifted job")?;
            for row in affected {
                let delta = to_effects.effect_on_row(row).unwrap_or(0.0)
                    - from_effects.effect_on_row(row).unwrap_or(0.0);
                *deltas.entry(row).or_default() += delta;
            }
        }
        let mut updated_activities = Vec::with_capacity(deltas.len());
        for (row, delta) in deltas {
            let next = self.activities[row] + delta;
            ensure!(
                next.is_finite(),
                "Repair row activity accumulation overflow"
            );
            updated_activities.push((row, next));
        }
        let next_objective = self.objective + objective_delta;
        ensure!(
            next_objective.is_finite(),
            "Repair objective accumulation overflow"
        );

        // Mutate only after every arithmetic/invariant check above succeeds.
        for &(job_id, from, to) in moves {
            self.values.entries.insert(from.variable_id, 0.0);
            self.values.entries.insert(to.variable_id, 1.0);
            self.selected.insert(job_id, Some(to));
        }
        self.objective = next_objective;
        for (row, activity) in updated_activities {
            self.activities[row] = activity;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RowRole {
    Assignment,
    Conflict,
    Cumulative,
    Resource,
    Capacity,
    Generic,
}
impl RowRole {
    fn is_capacity(self) -> bool {
        matches!(
            self,
            Self::Conflict | Self::Cumulative | Self::Resource | Self::Capacity
        )
    }
}

/// Small algebra adapter, built once. No coefficient or incidence duplication.
/// The greedy policy consumes this metadata plus the lifted CandidateEffects.
#[derive(Debug)]
struct RowRule {
    role: RowRole,
    rhs: f64,
    equality: Equality,
    scale: f64,
}
impl RowRule {
    fn violation(&self, activity: f64) -> f64 {
        violation(self.equality, self.rhs, activity)
    }
}

fn violation(equality: Equality, rhs: f64, activity: f64) -> f64 {
    match equality {
        Equality::EqualToZero => (activity - rhs).abs(),
        Equality::LessThanOrEqualToZero => (activity - rhs).max(0.0),
    }
}

#[cfg(test)]
fn row_rules(lifted: &LiftedModel<'_>) -> Vec<RowRule> {
    row_rules_with_check(lifted, &mut || Ok(())).expect("unlimited row preparation")
}

fn row_rules_with_check(
    lifted: &LiftedModel<'_>, check: &mut impl FnMut() -> Result<()>,
) -> Result<Vec<RowRule>> {
    let mut job_owners = HashSet::new();
    for job in lifted.jobs().values() {
        check()?;
        job_owners.insert(job.choice_group_id());
    }
    let mut rules = Vec::with_capacity(lifted.structure().rows.len());
    for (r, row) in lifted.structure().rows.iter().enumerate() {
        check()?;
        let role = if job_owners.contains(&r) {
            RowRole::Assignment
        } else if lifted.conflict_group(r).is_some() {
            RowRole::Conflict
        } else if lifted.cumulative_checkpoint(r).is_some() {
            RowRole::Cumulative
        } else if lifted.resource_slot(r).is_some() {
            RowRole::Resource
        } else if lifted.capacity_view(r).is_some() {
            RowRole::Capacity
        } else {
            RowRole::Generic
        };
        let mut scale = row.rhs.abs();
        for &(_, a) in &row.terms {
            check()?;
            scale = scale.max(a.abs());
        }
        rules.push(RowRule {
            role, rhs: row.rhs, equality: row.equality,
            scale: if scale == 0.0 { 1.0 } else { scale },
        });
    }
    Ok(rules)
}

/// In-place heapsort with cancellable comparisons/swaps. Cancellation leaves a
/// permutation, which callers must discard; no giant uninterrupted row sort.
fn sort_with_check<T>(
    values: &mut [T], compare: impl Fn(&T, &T) -> std::cmp::Ordering,
    check: &mut impl FnMut() -> Result<()>,
) -> Result<()> {
    fn sift<T>(
        values: &mut [T], mut root: usize, end: usize,
        compare: &impl Fn(&T, &T) -> std::cmp::Ordering,
        check: &mut impl FnMut() -> Result<()>,
    ) -> Result<()> {
        // Only internal nodes have children; this form also avoids 2*root overflow.
        while root < end / 2 {
            check()?;
            let mut child = root * 2 + 1;
            if child + 1 < end && compare(&values[child], &values[child + 1]).is_lt() {
                child += 1;
            }
            if !compare(&values[root], &values[child]).is_lt() { break; }
            values.swap(root, child);
            root = child;
        }
        Ok(())
    }
    let length = values.len();
    for root in (0..length / 2).rev() {
        check()?;
        sift(values, root, length, &compare, check)?;
    }
    for end in (1..values.len()).rev() {
        check()?;
        values.swap(0, end);
        sift(values, 0, end, &compare, check)?;
    }
    check()
}

#[derive(Debug)]
struct PreparedCandidate<'a> {
    start: StartCandidate,
    cost: f64,
    regret: f64,
    /// Borrow the cache in LiftedModel; never rebuild or clone sparse effects.
    effects: &'a CandidateEffects,
}
#[derive(Debug)]
struct PreparedJob<'a> {
    choice: &'a JobChoice,
    owner: &'a ChoiceGroup,
    domain: &'a JobDomain,
    candidates: Vec<PreparedCandidate<'a>>,
    affected_constraints: usize,
}

#[cfg(test)]
fn prepare_jobs<'a>(
    lifted: &'a LiftedModel<'_>,
    costs: &HashMap<u64, f64>,
    sign: f64,
    rules: &[RowRule],
) -> Result<Vec<PreparedJob<'a>>> {
    prepare_jobs_with_check(lifted, costs, sign, rules, &mut || Ok(()))
}

fn prepare_jobs_with_check<'a>(
    lifted: &'a LiftedModel<'_>, costs: &HashMap<u64, f64>, sign: f64,
    rules: &[RowRule], check: &mut impl FnMut() -> Result<()>,
) -> Result<Vec<PreparedJob<'a>>> {
    prepare_job_choices_with_check(
        lifted,
        lifted.jobs().values(),
        costs,
        sign,
        rules,
        check,
    )
}

fn prepare_job_choices_with_check<'a>(
    lifted: &'a LiftedModel<'_>,
    choices: impl ExactSizeIterator<Item = &'a JobChoice>,
    costs: &HashMap<u64, f64>,
    sign: f64,
    rules: &[RowRule],
    check: &mut impl FnMut() -> Result<()>,
) -> Result<Vec<PreparedJob<'a>>> {
    let mut jobs = Vec::with_capacity(choices.len());
    for choice in choices {
        check()?;
        let owner = lifted
            .choice_group_for_job(choice.job)
            .context("Missing job owner")?;
        let domain = lifted
            .job_domain(choice.job)
            .context("Missing effective job domain")?;
        ensure!(
            domain.choice_group == owner.row_index,
            "Job domain and owner disagree"
        );
        let mut candidates = Vec::with_capacity(domain.effective_available.len());
        let mut affected = BTreeSet::new();
        for &start in &domain.effective_available {
            check()?;
            let effects = lifted
                .candidate_effects(start.variable_id)
                .context("Missing candidate effects")?;
            for effect in &effects.row_effects {
                check()?;
                if rules[effect.row_index].role != RowRole::Assignment {
                    affected.insert(effect.row_index);
                }
            }
            candidates.push(PreparedCandidate {
                start,
                cost: costs.get(&start.variable_id).copied().unwrap_or(0.0),
                regret: 0.0,
                effects,
            });
        }
        // Same per-job regret as v1, avoiding overflow in max_cost-min_cost.
        let mut cost_scale = 0.0_f64;
        for c in &candidates {
            check()?;
            cost_scale = cost_scale.max(c.cost.abs());
        }
        if cost_scale > 0.0 {
            let mut low = f64::INFINITY;
            let mut high = f64::NEG_INFINITY;
            for c in &candidates {
                check()?;
                let normalized = sign * (c.cost / cost_scale);
                low = low.min(normalized);
                high = high.max(normalized);
            }
            if high > low {
                for c in &mut candidates {
                    check()?;
                    c.regret = (sign * (c.cost / cost_scale) - low) / (high - low);
                }
            }
        }
        jobs.push(PreparedJob {
            choice,
            owner,
            domain,
            candidates,
            affected_constraints: affected.len(),
        });
    }
    sort_with_check(&mut jobs, |a, b| {
        a.candidates
            .len()
            .cmp(&b.candidates.len())
            .then_with(|| b.affected_constraints.cmp(&a.affected_constraints))
            .then_with(|| a.choice.job.cmp(&b.choice.job))
    }, check)?;
    Ok(jobs)
}

/// Both scores are minimized lexicographically, exactly as in the first version.
#[derive(Debug, Clone, Copy)]
struct Score {
    violation_delta: f64,
    objective_regret: f64,
    resource_pressure: f64,
}
impl Score {
    fn secondary(self) -> f64 {
        self.objective_regret + self.resource_pressure
    }
    fn compare(self, other: Self) -> std::cmp::Ordering {
        self.violation_delta
            .total_cmp(&other.violation_delta)
            .then_with(|| self.secondary().total_cmp(&other.secondary()))
    }
}
fn score(
    state: &HeuristicState,
    candidate: &PreparedCandidate<'_>,
    rules: &[RowRule],
) -> Result<Score> {
    let mut result = Score {
        violation_delta: 0.0,
        objective_regret: candidate.regret,
        resource_pressure: 0.0,
    };
    for effect in &candidate.effects.row_effects {
        let r = effect.row_index;
        let rule = &rules[r];
        if rule.role == RowRole::Assignment {
            continue;
        }
        let old = state.activities[r];
        let new = old + effect.coefficient;
        ensure!(new.is_finite(), "Candidate row activity overflow");
        result.violation_delta += (rule.violation(new) - rule.violation(old)) / rule.scale;
        if rule.role.is_capacity() {
            // One charge per ORIGINAL row. Multiple cumulative checkpoints remain
            // separate constraints; do not assume equal job weights across them.
            let delta = effect.coefficient / rule.scale;
            result.resource_pressure += delta * (2.0 * (old / rule.scale) + delta);
        }
    }
    ensure!(
        result.violation_delta.is_finite() && result.secondary().is_finite(),
        "Non-finite candidate score"
    );
    Ok(result)
}

/// Semantic final tie-break only. Count distinct currently conflict-free starts
/// of OTHER unassigned jobs that this choice would newly block. Forbidden, bound-
/// excluded, already blocked and same-owner starts do not count. No domain edit.
fn future_conflict_loss(
    state: &HeuristicState,
    lifted: &LiftedModel<'_>,
    candidate: &PreparedCandidate<'_>,
    effective_owner_jobs: &HashMap<u64, i64>,
) -> usize {
    let owner = lifted.variable_owner(candidate.start.variable_id);
    let mut blocked = BTreeSet::new();
    for group in lifted.conflict_groups_for_variable(candidate.start.variable_id) {
        for peer in group
            .peers(candidate.start.variable_id)
            .into_iter()
            .flatten()
        {
            if lifted.variable_owner(peer) == owner {
                continue;
            }
            let Some(&job) = effective_owner_jobs.get(&peer) else {
                continue;
            };
            if state.selected[&job].is_none() && !state.conflict_blocked(lifted, peer) {
                blocked.insert(peer);
            }
        }
    }
    blocked.len()
}

#[derive(Debug)]
pub struct ViolatedRow {
    pub row_index: usize,
    pub constraint_id: u64,
    pub family: &'static str,
    pub activity: f64,
    pub rhs: f64,
    pub violation: f64,
    pub conflict_group: Option<ConflictGroupId>,
    pub resource_slot: Option<ResourceSlot>,
    pub cumulative_checkpoint: Option<CumulativeCheckpoint>,
}

/// Worst normalized slack among the ACTUAL checkpoints of a named part. This is
/// diagnostic context for repair, not a derived inventory profile or a new row.
#[derive(Debug)]
pub struct CumulativeBottleneck {
    pub part: i64,
    pub through_time: i64,
    pub row_index: usize,
    pub constraint_id: u64,
    pub slack: f64,
    pub normalized_slack: f64,
    pub violated_checkpoints: usize,
}
fn cumulative_bottlenecks(
    state: &HeuristicState,
    lifted: &LiftedModel<'_>,
    rules: &[RowRule],
) -> Vec<CumulativeBottleneck> {
    let mut result = Vec::new();
    for resource in lifted.cumulative_resources().values() {
        let mut worst: Option<(usize, f64)> = None;
        let mut violated_checkpoints = 0;
        // The view is ordered by (through_time, row_index). Keep the first tie.
        for &r in &resource.checkpoint_rows {
            let slack = rules[r].rhs - state.activities[r];
            let normalized = slack / rules[r].scale;
            if slack < -FEASIBILITY_TOL {
                violated_checkpoints += 1;
            }
            if worst.is_none_or(|(_, old)| normalized.total_cmp(&old).is_lt()) {
                worst = Some((r, normalized));
            }
        }
        if let Some((r, normalized_slack)) = worst {
            let checkpoint = lifted
                .cumulative_checkpoint(r)
                .expect("resource rows are checkpoints");
            result.push(CumulativeBottleneck {
                part: resource.part,
                through_time: checkpoint.through_time,
                row_index: r,
                constraint_id: lifted.structure().rows[r].constraint_id,
                slack: rules[r].rhs - state.activities[r],
                normalized_slack,
                violated_checkpoints,
            });
        }
    }
    result
}

#[derive(Debug)]
pub struct ConstructionDiagnostics {
    pub jobs_total: usize,
    pub jobs_assigned: usize,
    pub unassigned_jobs: Vec<i64>,
    pub job_order: Vec<i64>,
    pub candidates_scored: usize,
    pub fixed_zero_candidates_excluded: usize,
    pub unlifted_variables: usize,
    /// Generic owners without JobChoice enrichment are still not constructed.
    pub generic_choice_groups: usize,
    pub complete: bool,
    /// Independent original-model validation, including bounds and generic rows.
    pub initially_feasible: bool,
    pub bounds_feasible: bool,
    pub objective: f64,
    pub violated_rows: Vec<ViolatedRow>,
    pub total_violation: f64,
    pub max_violation: f64,
    pub total_normalized_violation: f64,
    pub cumulative_bottlenecks: Vec<CumulativeBottleneck>,
}
impl ConstructionDiagnostics {
    pub fn to_json(&self) -> Value {
        let mut families = BTreeMap::<&str, usize>::new();
        for row in &self.violated_rows {
            *families.entry(row.family).or_default() += 1;
        }
        json!({
            "jobs_total": self.jobs_total, "jobs_assigned": self.jobs_assigned,
            "unassigned_jobs": self.unassigned_jobs, "complete": self.complete,
            "initially_feasible": self.initially_feasible, "objective": self.objective,
            "bounds_feasible": self.bounds_feasible, "candidates_scored": self.candidates_scored,
            "fixed_zero_candidates_excluded": self.fixed_zero_candidates_excluded,
            "unlifted_variables": self.unlifted_variables, "generic_choice_groups": self.generic_choice_groups,
            "violated_rows": self.violated_rows.len(), "violation_families": families,
            "conflict_groups_violated": self.violated_rows.iter().filter(|r| r.conflict_group.is_some()).count(),
            "cumulative_resources_violated": self.cumulative_bottlenecks.iter().filter(|r| r.violated_checkpoints > 0).count(),
            "total_violation": self.total_violation, "max_violation": self.max_violation,
            "total_normalized_violation": self.total_normalized_violation,
            "feasibility_tolerance": FEASIBILITY_TOL,
        })
    }
}

#[derive(Debug)]
pub struct ConstructedCandidate {
    pub state: HeuristicState,
    pub diagnostics: ConstructionDiagnostics,
}
impl ConstructedCandidate {
    pub fn feasible_incumbent(&self) -> Option<&State> {
        self.diagnostics
            .initially_feasible
            .then_some(self.state.assignment())
    }
}

/// Same single-pass policy as v1; a LiftedModel of this exact Instance is required.
/// Non-job binaries retain deterministic defaults. Original OMMX evaluation is
/// the final feasibility gate; semantic views never certify a whole solution.
pub fn construct(instance: &Instance, lifted: &LiftedModel<'_>) -> Result<ConstructedCandidate> {
    let (rules, jobs, mut state) = prepare_construction(instance, lifted)?;
    let effective_owner_jobs: HashMap<_, _> = jobs
        .iter()
        .flat_map(|j| {
            j.domain
                .effective_available
                .iter()
                .map(move |c| (c.variable_id, j.choice.job))
        })
        .collect();
    let mut candidates_scored = 0;
    for job in &jobs {
        // The optional conflict-loss value is computed lazily, only on score ties.
        let mut best: Option<(usize, Score, Option<usize>)> = None;
        for (i, candidate) in job.candidates.iter().enumerate() {
            let candidate_score = score(&state, candidate, &rules)?;
            candidates_scored += 1;
            let mut candidate_loss = None;
            let better = if let Some((old, old_score, old_loss)) = &mut best {
                match candidate_score.compare(*old_score) {
                    std::cmp::Ordering::Less => true,
                    std::cmp::Ordering::Greater => false,
                    std::cmp::Ordering::Equal => {
                        let loss =
                            future_conflict_loss(&state, lifted, candidate, &effective_owner_jobs);
                        candidate_loss = Some(loss);
                        let previous = *old_loss.get_or_insert_with(|| {
                            future_conflict_loss(
                                &state,
                                lifted,
                                &job.candidates[*old],
                                &effective_owner_jobs,
                            )
                        });
                        (loss, candidate.start.time, candidate.start.variable_id)
                            < (
                                previous,
                                job.candidates[*old].start.time,
                                job.candidates[*old].start.variable_id,
                            )
                    }
                }
            } else {
                true
            };
            if better {
                best = Some((i, candidate_score, candidate_loss));
            }
        }
        if let Some((i, _, _)) = best {
            state.select(job, &job.candidates[i])?;
        }
    }

    let order = jobs.iter().map(|j| j.choice.job).collect();
    finish_construction(instance, lifted, &jobs, &rules, state, candidates_scored, order)
}

fn prepare_construction<'a>(
    instance: &Instance,
    lifted: &'a LiftedModel<'_>,
) -> Result<(Vec<RowRule>, Vec<PreparedJob<'a>>, HeuristicState)> {
    prepare_construction_with_check(instance, lifted, &mut || Ok(()))
}

fn prepare_construction_with_check<'a>(
    instance: &Instance, lifted: &'a LiftedModel<'_>,
    check: &mut impl FnMut() -> Result<()>,
) -> Result<(Vec<RowRule>, Vec<PreparedJob<'a>>, HeuristicState)> {
    check()?;
    ensure!(
        instance.objective().as_linear().is_some(),
        "Construction requires a linear objective"
    );
    ensure!(
        instance.removed_constraints().is_empty(),
        "Construction requires an untransformed model"
    );
    let rules = row_rules_with_check(lifted, check)?;
    let mut costs = HashMap::<u64, f64>::new();
    for (id, c) in instance.objective().linear_terms() {
        check()?;
        ensure!(
            c.into_inner().is_finite(),
            "Non-finite objective coefficient"
        );
        *costs.entry(id.into_inner()).or_default() += c.into_inner();
    }
    for cost in costs.values() {
        check()?;
        ensure!(cost.is_finite(), "Objective coefficient accumulation overflow");
    }
    let sign = if instance.sense() == Sense::Minimize {
        1.0
    } else {
        -1.0
    };
    let jobs = prepare_jobs_with_check(lifted, &costs, sign, &rules, check)?;
    let mut selected = BTreeMap::new();
    for &j in lifted.jobs().keys() {
        check()?;
        selected.insert(j, None);
    }
    let mut state = HeuristicState {
        selected,
        values: State::from(HashMap::<u64, f64>::new()),
        objective: instance.objective().constant_term(),
        activities: vec![0.0; rules.len()],
    };
    for (id, variable) in instance.decision_variables() {
        check()?;
        let id = id.into_inner();
        ensure!(
            variable.kind() == Kind::Binary && variable.substituted_value().is_none(),
            "Construction supports unsubstituted binary variables only"
        );
        let (lo, hi) = (variable.bound().lower(), variable.bound().upper());
        let zero = lo <= 0.0 && 0.0 <= hi;
        let one = lo <= 1.0 && 1.0 <= hi;
        ensure!(zero || one, "Variable {id} has an empty binary domain");
        let scheduled = lifted
            .variable_owner(id)
            .is_some_and(|r| rules[r].role == RowRole::Assignment);
        // Group ownership, including excluded options, comes from ChoiceGroup.
        // A forced-one job still starts unset and is selected exactly once below.
        let value = if scheduled || lifted.is_forbidden_start(id) || zero {
            0.0
        } else {
            1.0
        };
        state.values.entries.insert(id, value);
        state.objective += costs.get(&id).copied().unwrap_or(0.0) * value;
        if value != 0.0 {
            // Even unlifted baseline contributions use the shared effect cache.
            let effects = lifted
                .candidate_effects(id)
                .context("Missing baseline effects")?;
            for effect in &effects.row_effects {
                check()?;
                state.activities[effect.row_index] += effect.coefficient * value;
            }
        }
    }
    ensure!(state.objective.is_finite(), "Initial objective overflow");
    for activity in &state.activities {
        check()?;
        ensure!(activity.is_finite(), "Initial activity overflow");
    }

    Ok((rules, jobs, state))
}

fn finish_construction(
    instance: &Instance,
    lifted: &LiftedModel<'_>,
    jobs: &[PreparedJob<'_>],
    rules: &[RowRule],
    state: HeuristicState,
    candidates_scored: usize,
    job_order: Vec<i64>,
) -> Result<ConstructedCandidate> {
    let unassigned_jobs: Vec<_> = state
        .selected
        .iter()
        .filter_map(|(&j, c)| c.is_none().then_some(j))
        .collect();
    let complete = unassigned_jobs.is_empty();
    let checked = instance.evaluate(&state.values, ATol::new(FEASIBILITY_TOL)?)?;
    ensure!(
        checked.objective().is_finite(),
        "Non-finite original-model objective"
    );
    let mut violated_rows = Vec::new();
    let mut total_violation = 0.0;
    let mut max_violation = 0.0_f64;
    let mut total_normalized_violation = 0.0;
    for (r, row) in lifted.structure().rows.iter().enumerate() {
        let v = rules[r].violation(state.activities[r]);
        if v > FEASIBILITY_TOL {
            total_violation += v;
            max_violation = max_violation.max(v);
            total_normalized_violation += v / rules[r].scale;
            violated_rows.push(ViolatedRow {
                row_index: r,
                constraint_id: row.constraint_id,
                family: row.classification.kind.family(),
                activity: state.activities[r],
                rhs: row.rhs,
                violation: v,
                conflict_group: lifted.conflict_group(r).map(|g| g.row_index),
                resource_slot: lifted.resource_slot(r).cloned(),
                cumulative_checkpoint: lifted.cumulative_checkpoint(r).copied(),
            });
        }
    }
    ensure!(
        total_violation.is_finite() && total_normalized_violation.is_finite(),
        "Violation diagnostic accumulation overflow"
    );
    let diagnostics = ConstructionDiagnostics {
        jobs_total: jobs.len(),
        jobs_assigned: jobs.len() - unassigned_jobs.len(),
        unassigned_jobs,
        job_order,
        candidates_scored,
        fixed_zero_candidates_excluded: jobs
            .iter()
            .map(|j| j.domain.bounds_available.len() - j.domain.effective_available.len())
            .sum(),
        unlifted_variables: lifted.unlifted_variables().len(),
        generic_choice_groups: lifted.choice_groups().len() - jobs.len(),
        complete,
        initially_feasible: complete && checked.feasible(),
        bounds_feasible: checked.feasible_decision_variables(),
        objective: *checked.objective(),
        violated_rows,
        total_violation,
        max_violation,
        total_normalized_violation,
        cumulative_bottlenecks: cumulative_bottlenecks(&state, lifted, &rules),
    };
    Ok(ConstructedCandidate { state, diagnostics })
}

#[cfg(test)]
#[path = "solver_tests/constructive_test.rs"]
mod tests;
