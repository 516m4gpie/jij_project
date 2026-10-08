//! Budgeted live-domain construction over the existing lifted representation.
//! Caches are disposable guidance; Instance, effective domains and B&B bounds
//! remain immutable. Only original-model validation authorizes an incumbent.
use super::{
    ConstructedCandidate, HeuristicState, PreparedCandidate, PreparedJob, RowRole,
    RowRule, finish_construction, prepare_construction_with_check, sort_with_check,
    prepare_job_choices_with_check, row_rules_with_check,
};
use crate::{bnb::FEASIBILITY_TOL, lifted::LiftedModel, search_budget::Deadline};
use anyhow::{Context, Result, ensure};
use ommx::{Equality, Instance, Sense};
use serde_json::{Value, json};
use std::{cmp::Ordering, collections::{BTreeMap, BTreeSet, HashMap}, time::Instant};

#[derive(Debug, Clone, Copy)]
pub struct DynamicConfig {
    pub max_lookahead_entries: usize,
    pub max_work: usize,
    pub completion_reserve_fraction: f64,

    /// Deterministic cap on jobs handled by the expensive dynamic phase.
    /// The remaining jobs are completed by the cheap tail.
    pub max_dynamic_jobs: usize,
    pub use_wall_clock: bool,
}

impl Default for DynamicConfig {
    fn default() -> Self {
        Self {
            max_lookahead_entries: 20_000,
            max_work: 500_000_000,
            completion_reserve_fraction: 0.30,
            max_dynamic_jobs: usize::MAX,
            use_wall_clock: true,
        }
    }
}

#[derive(Debug, Default)]
pub struct DynamicDiagnostics {
    pub candidates_scored: usize,
    pub candidates_filtered: usize,
    pub lookahead_candidates: usize,
    pub lookahead_entries: usize,
    pub lookahead_truncated_jobs: usize,
    pub priority_refreshes: usize,
    pub empty_live_domain_selections: usize,
    pub budget_completion_jobs: usize,
    pub completion_candidates_scored: usize,
    pub completion_dead_ends: usize,
    pub context_ready: bool,
    pub context_discarded: bool,
    pub dynamic_stop: &'static str,
    pub work: usize,
    pub preparation_work: usize,
    pub context_work: usize,
    pub preparation_seconds: f64,
    pub context_seconds: f64,
    pub search_seconds: f64,
    pub validation_seconds: f64,
    pub elapsed_seconds: f64,
    pub termination: &'static str,
}

impl DynamicDiagnostics {
    pub fn to_json(&self) -> Value {
        json!({
            "policy": "dynamic_lifted", "termination": self.termination,
            "dynamic_stop": self.dynamic_stop,
            "context_ready": self.context_ready, "context_discarded": self.context_discarded,
            "candidates_scored": self.candidates_scored,
            "candidates_filtered": self.candidates_filtered,
            "lookahead_candidates": self.lookahead_candidates,
            "lookahead_entries": self.lookahead_entries,
            "lookahead_truncated_jobs": self.lookahead_truncated_jobs,
            "priority_refreshes": self.priority_refreshes,
            "empty_live_domain_selections": self.empty_live_domain_selections,
            "budget_completion_jobs": self.budget_completion_jobs,
            "completion_candidates_scored": self.completion_candidates_scored,
            "completion_dead_ends": self.completion_dead_ends,
            "work": self.work, "preparation_work": self.preparation_work,
            "context_work": self.context_work,
            "preparation_seconds": self.preparation_seconds,
            "context_seconds": self.context_seconds, "search_seconds": self.search_seconds,
            "validation_seconds": self.validation_seconds,
            "elapsed_seconds": self.elapsed_seconds,
        })
    }
}

#[derive(Debug)]
pub struct DynamicResult {
    pub candidate: ConstructedCandidate,
    pub diagnostics: DynamicDiagnostics,
}

#[derive(Clone, Copy)]
enum Phase { Dynamic, Total }

/// Private typed cancellation, distinct from malformed-model/arithmetic errors.
#[derive(Debug)]
struct BudgetStop(&'static str);
impl std::fmt::Display for BudgetStop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "dynamic construction {}", self.0)
    }
}
impl std::error::Error for BudgetStop {}

struct Budget {
    start: Instant,
    seconds: f64,
    limit: usize,
    dynamic_seconds: f64,
    dynamic_limit: usize,
    used: usize,
    use_wall_clock: bool,
}

impl Budget {
    fn caps(&self, phase: Phase) -> (f64, usize) {
        match phase {
            Phase::Dynamic => (self.dynamic_seconds, self.dynamic_limit),
            Phase::Total => (self.seconds, self.limit),
        }
    }
    fn check(&self, phase: Phase) -> Result<()> {
        let (seconds, limit) = self.caps(phase);
        if self.used >= limit { return Err(BudgetStop("work_limit").into()); }
        if self.use_wall_clock
            && self.start.elapsed().as_secs_f64() >= seconds
        {
            return Err(BudgetStop("time_limit").into());
        }
        Ok(())
    }
    fn tick(&mut self, phase: Phase) -> Result<()> {
        self.used = self.used.saturating_add(1);
        let (_, limit) = self.caps(phase);
        if self.used >= limit { return Err(BudgetStop("work_limit").into()); }
        // At most 127 small loop operations between clock polls. Phase entries
        // and commits always check the clock, including a zero-second budget.
        if self.used % 128 == 0 { self.check(phase)?; }
        Ok(())
    }
    fn charge_commit(&mut self, effects: usize) -> Result<()> {
        // select checks then applies every effect atomically; charge both passes
        // before entering it instead of interrupting a partially committed state.
        self.check(Phase::Total)?;
        let charge = effects.saturating_mul(2).saturating_add(1);
        if charge >= self.limit.saturating_sub(self.used) {
            return Err(BudgetStop("work_limit").into());
        }
        self.used += charge;
        self.check(Phase::Total)
    }
}

/// Coefficients are normalized once per canonical row. Implicit zeros count in
/// min/max/mean; live-domain filtering never shrinks the generic row intervals.
struct BlockRow {
    min: f64,
    max: f64,
    all_sum: f64,
    live_sum: f64,
    occurrences: usize,
}

struct Domain {
    live: Vec<bool>,
    count: usize,
    assigned: bool,
    rows: BTreeMap<usize, BlockRow>,
}

impl Domain {
    fn mean(&self, row: &BlockRow) -> f64 {
        if self.count > 0 {
            row.live_sum / self.count as f64
        } else if !self.live.is_empty() {
            // An unassigned dead-end job still has demand.
            row.all_sum / self.live.len() as f64
        } else { 0.0 }
    }
}

#[derive(Clone, Copy)]
struct Incidence { job: usize, candidate: usize, coefficient: f64 }

/// All priorities, including exposure, are cached. Total ordering of floats
/// keeps BTreeSet equality consistent; job identity breaks every remaining tie.
#[derive(Clone, Copy)]
struct Priority {
    count: usize,
    exposure: f64,
    constraints: usize,
    job_id: i64,
    index: usize,
}
impl Ord for Priority {
    fn cmp(&self, other: &Self) -> Ordering {
        self.count.cmp(&other.count)
            .then_with(|| other.exposure.total_cmp(&self.exposure))
            .then_with(|| other.constraints.cmp(&self.constraints))
            .then_with(|| self.job_id.cmp(&other.job_id))
            .then_with(|| self.index.cmp(&other.index))
    }
}
impl PartialOrd for Priority {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> { Some(self.cmp(other)) }
}
impl PartialEq for Priority {
    fn eq(&self, other: &Self) -> bool { self.cmp(other).is_eq() }
}
impl Eq for Priority {}

struct LiveContext {
    domains: Vec<Domain>,
    frontier: BTreeSet<Priority>,
    priorities: Vec<Option<Priority>>,
    packing_entries: Vec<Vec<Incidence>>,
    /// Unique job incidence for exposure invalidation, including jobs whose live
    /// domain does not change when a shared packing row's slack decreases.
    row_jobs: Vec<Vec<usize>>,
    cursors: Vec<usize>,
    forecast: Vec<f64>,
    remaining_min: Vec<f64>,
    remaining_max: Vec<f64>,
}

impl LiveContext {
    fn new(
        jobs: &[PreparedJob<'_>], rules: &[RowRule], state: &HeuristicState,
        budget: &mut Budget, diagnostics: &mut DynamicDiagnostics,
    ) -> Result<Self> {
        budget.check(Phase::Dynamic)?;
        let mut context = Self {
            domains: Vec::new(), frontier: BTreeSet::new(), priorities: Vec::new(),
            packing_entries: Vec::new(), row_jobs: Vec::new(), cursors: Vec::new(),
            forecast: Vec::new(), remaining_min: Vec::new(), remaining_max: Vec::new(),
        };
        for _ in rules {
            budget.tick(Phase::Dynamic)?;
            context.packing_entries.push(Vec::new());
            context.row_jobs.push(Vec::new());
            context.cursors.push(0);
            context.forecast.push(0.0);
            context.remaining_min.push(0.0);
            context.remaining_max.push(0.0);
        }
        for (j, job) in jobs.iter().enumerate() {
            budget.tick(Phase::Dynamic)?;
            let mut rows = BTreeMap::<usize, BlockRow>::new();
            let mut live = Vec::new();
            for (c, candidate) in job.candidates.iter().enumerate() {
                budget.tick(Phase::Dynamic)?;
                live.push(true);
                for effect in &candidate.effects.row_effects {
                    budget.tick(Phase::Dynamic)?;
                    let r = effect.row_index;
                    if rules[r].role == RowRole::Assignment { continue; }
                    let a = effect.coefficient / rules[r].scale;
                    let row = rows.entry(r).or_insert(BlockRow {
                        min: a, max: a, all_sum: 0.0, live_sum: 0.0, occurrences: 0,
                    });
                    row.min = row.min.min(a);
                    row.max = row.max.max(a);
                    row.all_sum += a;
                    row.live_sum += a;
                    row.occurrences += 1;
                    if rules[r].role.is_capacity() {
                        ensure!(rules[r].equality == Equality::LessThanOrEqualToZero
                            && effect.coefficient > 0.0,
                            "Dynamic filtering requires positive packing effects");
                        context.packing_entries[r].push(Incidence {
                            job: j, candidate: c, coefficient: effect.coefficient,
                        });
                    }
                }
            }
            for row in rows.values_mut() {
                budget.tick(Phase::Dynamic)?;
                if row.occurrences < job.candidates.len() {
                    row.min = row.min.min(0.0);
                    row.max = row.max.max(0.0);
                }
            }
            let domain = Domain { live, count: job.candidates.len(), assigned: false, rows };
            for (&r, row) in &domain.rows {
                budget.tick(Phase::Dynamic)?;
                context.forecast[r] += domain.mean(row);
                context.remaining_min[r] += row.min;
                context.remaining_max[r] += row.max;
                ensure!(context.forecast[r].is_finite()
                    && context.remaining_min[r].is_finite()
                    && context.remaining_max[r].is_finite(), "Non-finite demand forecast");
                if rules[r].role.is_capacity() { context.row_jobs[r].push(j); }
            }
            context.domains.push(domain);
            context.priorities.push(None);
        }
        for entries in &mut context.packing_entries {
            budget.tick(Phase::Dynamic)?;
            sort_with_check(entries, |a, b| b.coefficient.total_cmp(&a.coefficient)
                .then_with(|| (a.job, a.candidate).cmp(&(b.job, b.candidate))),
                &mut || budget.tick(Phase::Dynamic))?;
        }
        // Initial filtering is also cancellable. A partially built context never
        // escapes this function; callers can still complete from actual state.
        context.refresh(0..rules.len(), jobs, rules, state, budget, diagnostics)?;
        // Include jobs with no packing incidence, which refresh does not visit.
        for j in 0..jobs.len() {
            budget.tick(Phase::Dynamic)?;
            if context.priorities[j].is_none() && !jobs[j].candidates.is_empty() {
                context.update_priority(j, jobs, rules, state, budget, diagnostics)?;
            }
        }
        budget.check(Phase::Dynamic)?;
        Ok(context)
    }

    fn adjust_forecast(&mut self, job: usize, sign: f64, budget: &mut Budget) -> Result<()> {
        let domain = &self.domains[job];
        for (&r, row) in &domain.rows {
            budget.tick(Phase::Dynamic)?;
            self.forecast[r] += sign * domain.mean(row);
            ensure!(self.forecast[r].is_finite(), "Non-finite updated demand forecast");
        }
        Ok(())
    }

    fn remove_job(&mut self, job: usize, budget: &mut Budget) -> Result<()> {
        self.adjust_forecast(job, -1.0, budget)?;
        if let Some(old) = self.priorities[job].take() { self.frontier.remove(&old); }
        let domain = &mut self.domains[job];
        domain.assigned = true;
        for (&r, row) in &domain.rows {
            budget.tick(Phase::Dynamic)?;
            self.remaining_min[r] -= row.min;
            self.remaining_max[r] -= row.max;
        }
        Ok(())
    }

    fn update_priority(
        &mut self, job: usize, jobs: &[PreparedJob<'_>], rules: &[RowRule],
        state: &HeuristicState, budget: &mut Budget, diagnostics: &mut DynamicDiagnostics,
    ) -> Result<()> {
        budget.tick(Phase::Dynamic)?;
        if let Some(old) = self.priorities[job].take() { self.frontier.remove(&old); }
        let domain = &self.domains[job];
        if domain.assigned || jobs[job].candidates.is_empty() { return Ok(()); }
        let mut exposure = 0.0_f64;
        for (&r, row) in &domain.rows {
            budget.tick(Phase::Dynamic)?;
            if rules[r].role.is_capacity() {
                let slack = (rules[r].rhs - state.activities[r]) / rules[r].scale;
                exposure = exposure.max(domain.mean(row).max(0.0) / slack.max(1.0e-6));
            }
        }
        ensure!(exposure.is_finite(), "Non-finite job exposure");
        let priority = Priority {
            count: domain.count, exposure, constraints: jobs[job].affected_constraints,
            job_id: jobs[job].choice.job, index: job,
        };
        self.frontier.insert(priority);
        self.priorities[job] = Some(priority);
        diagnostics.priority_refreshes += 1;
        Ok(())
    }

    /// Cancellation may leave caches partially updated. The caller MUST abandon
    /// this entire context on Err; HeuristicState is independent and remains valid.
    fn refresh(
        &mut self, changed_rows: impl IntoIterator<Item = usize>,
        jobs: &[PreparedJob<'_>], rules: &[RowRule], state: &HeuristicState,
        budget: &mut Budget, diagnostics: &mut DynamicDiagnostics,
    ) -> Result<()> {
        budget.check(Phase::Dynamic)?;
        let mut lost_jobs = BTreeSet::new();
        let mut priority_dirty = BTreeSet::new();
        for r in changed_rows {
            budget.tick(Phase::Dynamic)?;
            if !rules[r].role.is_capacity() { continue; }
            for &j in &self.row_jobs[r] {
                budget.tick(Phase::Dynamic)?;
                if !self.domains[j].assigned { priority_dirty.insert(j); }
            }
            while self.cursors[r] < self.packing_entries[r].len() {
                budget.tick(Phase::Dynamic)?;
                let entry = self.packing_entries[r][self.cursors[r]];
                if !packing_blocked(state.activities[r], entry.coefficient, &rules[r]) { break; }
                self.cursors[r] += 1;
                if self.domains[entry.job].assigned
                    || !self.domains[entry.job].live[entry.candidate] { continue; }
                if lost_jobs.insert(entry.job) {
                    self.adjust_forecast(entry.job, -1.0, budget)?;
                }
                priority_dirty.insert(entry.job);
                let domain = &mut self.domains[entry.job];
                domain.live[entry.candidate] = false;
                domain.count -= 1;
                diagnostics.candidates_filtered += 1;
                for effect in &jobs[entry.job].candidates[entry.candidate].effects.row_effects {
                    budget.tick(Phase::Dynamic)?;
                    if let Some(row) = domain.rows.get_mut(&effect.row_index) {
                        row.live_sum -= effect.coefficient / rules[effect.row_index].scale;
                    }
                }
            }
        }
        for job in lost_jobs { self.adjust_forecast(job, 1.0, budget)?; }
        for job in priority_dirty {
            self.update_priority(job, jobs, rules, state, budget, diagnostics)?;
        }
        budget.check(Phase::Dynamic)
    }
}

fn packing_blocked(activity: f64, coefficient: f64, rule: &RowRule) -> bool {
    let next = activity + coefficient;
    !next.is_finite() || next - rule.rhs > FEASIBILITY_TOL
}

fn interval_gap(rule: &RowRule, low: f64, high: f64) -> f64 {
    let rhs = rule.rhs / rule.scale;
    let tolerance = FEASIBILITY_TOL / rule.scale;
    match rule.equality {
        Equality::LessThanOrEqualToZero => (low - rhs - tolerance).max(0.0),
        Equality::EqualToZero => (low - rhs - tolerance).max(0.0)
            + (rhs - high - tolerance).max(0.0),
    }
}

#[derive(Clone, Copy)]
struct Score { violation: f64, emptied: usize, loss: f64, pressure: f64, regret: f64 }
impl Score {
    fn compare(self, other: Self) -> Ordering {
        self.violation.total_cmp(&other.violation)
            .then_with(|| self.emptied.cmp(&other.emptied))
            .then_with(|| self.loss.total_cmp(&other.loss))
            .then_with(|| self.pressure.total_cmp(&other.pressure))
            .then_with(|| self.regret.total_cmp(&other.regret))
    }
}

fn compare_candidates(job: &PreparedJob<'_>, a: (usize, Score), b: (usize, Score)) -> Ordering {
    let first = job.candidates[a.0].start;
    let second = job.candidates[b.0].start;
    a.1.compare(b.1).then_with(||
        (first.time, first.variable_id).cmp(&(second.time, second.variable_id)))
}

fn score_candidate(
    job: usize, candidate: &PreparedCandidate<'_>, context: &LiveContext,
    state: &HeuristicState, rules: &[RowRule], generic_base: f64, budget: &mut Budget,
) -> Result<Score> {
    let domain = &context.domains[job];
    let mut score = Score {
        violation: generic_base, emptied: 0, loss: 0.0, pressure: 0.0, regret: candidate.regret,
    };
    for effect in &candidate.effects.row_effects {
        budget.tick(Phase::Dynamic)?;
        let r = effect.row_index;
        let rule = &rules[r];
        if rule.role == RowRole::Assignment { continue; }
        let contribution = &domain.rows[&r];
        let a = effect.coefficient / rule.scale;
        let current = state.activities[r] / rule.scale;
        if rule.role.is_capacity() {
            let next = state.activities[r] + effect.coefficient;
            ensure!(next.is_finite(), "Dynamic candidate activity overflow");
            score.violation += ((next - rule.rhs - FEASIBILITY_TOL).max(0.0)
                - (state.activities[r] - rule.rhs - FEASIBILITY_TOL).max(0.0)) / rule.scale;
            let other_demand = (context.forecast[r] - domain.mean(contribution)).max(0.0);
            score.pressure += a * (2.0 * (current + other_demand) + a);
        } else {
            let low = current + context.remaining_min[r] - contribution.min;
            let high = current + context.remaining_max[r] - contribution.max;
            score.violation += interval_gap(rule, low + a, high + a) - interval_gap(rule, low, high);
        }
    }
    score.violation = score.violation.max(0.0);
    ensure!(score.violation.is_finite() && score.pressure.is_finite(),
        "Non-finite dynamic candidate score");
    Ok(score)
}

/// None means the local incidence cap interrupted this estimate, not zero loss.
/// Budget cancellation propagates separately and discards this decision's estimates.
fn option_loss(
    job: usize, candidate: &PreparedCandidate<'_>, context: &LiveContext,
    state: &HeuristicState, rules: &[RowRule], config: DynamicConfig,
    budget: &mut Budget, diagnostics: &mut DynamicDiagnostics,
) -> Result<Option<(usize, f64)>> {
    let mut lost = BTreeSet::new();
    let mut visits = 0;
    for effect in &candidate.effects.row_effects {
        budget.tick(Phase::Dynamic)?;
        let r = effect.row_index;
        if !rules[r].role.is_capacity() { continue; }
        let load = state.activities[r] + effect.coefficient;
        for entry in &context.packing_entries[r][context.cursors[r]..] {
            if visits >= config.max_lookahead_entries { return Ok(None); }
            budget.tick(Phase::Dynamic)?;
            visits += 1;
            diagnostics.lookahead_entries += 1;
            if !packing_blocked(load, entry.coefficient, &rules[r]) { break; }
            let peer = &context.domains[entry.job];
            if entry.job != job && !peer.assigned && peer.live[entry.candidate] {
                lost.insert((entry.job, entry.candidate));
            }
        }
    }
    let mut counts = BTreeMap::<usize, usize>::new();
    for (peer, _) in lost {
        budget.tick(Phase::Dynamic)?;
        *counts.entry(peer).or_default() += 1;
    }
    let mut emptied = 0;
    let mut loss = 0.0;
    for (peer, count) in counts {
        budget.tick(Phase::Dynamic)?;
        let before = context.domains[peer].count;
        if count == before { emptied += 1; }
        loss += count as f64 / before as f64;
    }
    Ok(Some((emptied, loss)))
}

fn choose_candidate(
    job: usize, jobs: &[PreparedJob<'_>], context: &LiveContext,
    state: &HeuristicState, rules: &[RowRule], config: DynamicConfig,
    budget: &mut Budget, diagnostics: &mut DynamicDiagnostics,
) -> Result<usize> {
    budget.check(Phase::Dynamic)?;
    let domain = &context.domains[job];
    let mut generic_base = 0.0;
    for (&r, contribution) in &domain.rows {
        budget.tick(Phase::Dynamic)?;
        if !rules[r].role.is_capacity() {
            let current = state.activities[r] / rules[r].scale;
            generic_base += interval_gap(&rules[r],
                current + context.remaining_min[r] - contribution.min,
                current + context.remaining_max[r] - contribution.max);
        }
    }
    let mut candidates = Vec::new();
    let mut cheap_best: Option<(usize, Score)> = None;
    for (c, candidate) in jobs[job].candidates.iter().enumerate() {
        budget.tick(Phase::Dynamic)?;
        if domain.count > 0 && !domain.live[c] { continue; }
        let score = score_candidate(job, candidate, context, state, rules, generic_base, budget)?;
        diagnostics.candidates_scored += 1;
        if cheap_best.is_none_or(|old| compare_candidates(&jobs[job], (c, score), old).is_lt()) {
            cheap_best = Some((c, score));
        }
        candidates.push((c, score));
    }
    let cheap_best = cheap_best.ok_or_else(|| anyhow::anyhow!("No effective candidate in frontier"))?;
    let minimum_violation = cheap_best.1.violation;
    // No pressure/regret shortlist: higher primary violation can never win the
    // lexicographic score, but EVERY primary-score tie is eligible for lookahead.
    let mut best: Option<(usize, Score)> = None;
    for (c, mut score) in candidates {
        budget.tick(Phase::Dynamic)?;
        if score.violation.total_cmp(&minimum_violation) != Ordering::Equal { continue; }
        diagnostics.lookahead_candidates += 1;
        let loss = match option_loss(job, &jobs[job].candidates[c], context, state,
            rules, config, budget, diagnostics) {
            Ok(Some(loss)) => loss,
            Ok(None) => {
                diagnostics.lookahead_truncated_jobs += 1;
                return Ok(cheap_best.0);
            }
            Err(error) if error.downcast_ref::<BudgetStop>().is_some() => {
                // Cheap scores already cover the whole domain. Preserve that
                // safe decision and ignore all partially computed option losses.
                diagnostics.lookahead_truncated_jobs += 1;
                return Ok(cheap_best.0);
            }
            Err(error) => return Err(error),
        };
        score.emptied = loss.0;
        score.loss = loss.1;
        if best.is_none_or(|old| compare_candidates(&jobs[job], (c, score), old).is_lt()) {
            best = Some((c, score));
        }
    }
    Ok(best.unwrap_or(cheap_best).0)
}

/// No reverse incidence/caches needed. Recompute packing availability against
/// CURRENT committed loads on every job; zero usable starts permits a least-bad
/// effective-domain fallback. Generic rows retain the old static advisory score.
fn complete_tail(
    jobs: &[PreparedJob<'_>], rules: &[RowRule], state: &mut HeuristicState,
    order: &mut Vec<i64>, budget: &mut Budget, diagnostics: &mut DynamicDiagnostics,
) -> Result<()> {
    budget.check(Phase::Total)?;
    for job in jobs {
        budget.tick(Phase::Total)?;
        if state.selected[&job.choice.job].is_some() { continue; }
        let mut best_live: Option<(usize, Score)> = None;
        let mut best_any: Option<(usize, Score)> = None;
        for (c, candidate) in job.candidates.iter().enumerate() {
            budget.tick(Phase::Total)?;
            let mut usable = true;
            let mut score = Score {
                violation: 0.0, emptied: 0, loss: 0.0, pressure: 0.0, regret: candidate.regret,
            };
            for effect in &candidate.effects.row_effects {
                budget.tick(Phase::Total)?;
                let r = effect.row_index;
                let rule = &rules[r];
                if rule.role == RowRole::Assignment { continue; }
                let old = state.activities[r];
                let next = old + effect.coefficient;
                ensure!(next.is_finite(), "Completion candidate activity overflow");
                score.violation += (rule.violation(next) - rule.violation(old)) / rule.scale;
                if rule.role.is_capacity() {
                    usable &= !packing_blocked(old, effect.coefficient, rule);
                    let a = effect.coefficient / rule.scale;
                    score.pressure += a * (2.0 * old / rule.scale + a);
                }
            }
            ensure!(score.violation.is_finite() && score.pressure.is_finite(),
                "Non-finite completion score");
            diagnostics.completion_candidates_scored += 1;
            if best_any.is_none_or(|old| compare_candidates(job, (c, score), old).is_lt()) {
                best_any = Some((c, score));
            }
            if usable && best_live.is_none_or(|old| compare_candidates(job, (c, score), old).is_lt()) {
                best_live = Some((c, score));
            }
        }
        budget.check(Phase::Total)?;
        if let Some((c, _)) = best_live.or(best_any) {
            budget.charge_commit(job.candidates[c].effects.row_effects.len())?;
            if best_live.is_none() { diagnostics.completion_dead_ends += 1; }
            state.select(job, &job.candidates[c])?;
            order.push(job.choice.job);
            diagnostics.budget_completion_jobs += 1;
        }
    }
    Ok(())
}

/// Shared driver: the original dynamic policy and tail, for either all jobs or
/// only released jobs. LiveContext itself does not need a subset-specific path.
fn run_prepared(
    jobs: &[PreparedJob<'_>], rules: &[RowRule], state: &mut HeuristicState,
    config: DynamicConfig, budget: &mut Budget, diagnostics: &mut DynamicDiagnostics,
    order: &mut Vec<i64>,
) -> Result<()> {
    // Scope is deliberate: no context survives a cancellation into completion.
    let dynamic = (|| -> Result<()> {
        let context_start = Instant::now();
        let work_before = budget.used;
        let initialized = LiveContext::new(jobs, rules, state, budget, diagnostics);
        diagnostics.context_seconds = context_start.elapsed().as_secs_f64();
        diagnostics.context_work = budget.used - work_before;
        let mut context = initialized?;
        diagnostics.context_ready = true;
        let mut dynamic_jobs = 0usize;

        while let Some(priority) = context.frontier.first().copied() {
            if dynamic_jobs >= config.max_dynamic_jobs {
                return Err(BudgetStop("job_limit").into());
            }
            budget.check(Phase::Dynamic)?;
            budget.tick(Phase::Dynamic)?;
            let job = priority.index;
            let c = choose_candidate(job, jobs, &context, state, rules, config,
                budget, diagnostics)?;
            // A complete cheap score can survive a dynamic lookahead cutoff.
            // Committing it requires time/work in the TOTAL budget, then any
            // interrupted cache update exits the dynamic phase permanently.
            budget.check(Phase::Total)?;
            let candidate = &jobs[job].candidates[c];
            budget.charge_commit(candidate.effects.row_effects.len())?;
            if context.domains[job].count == 0 { diagnostics.empty_live_domain_selections += 1; }
            state.select(&jobs[job], candidate)?;
            order.push(jobs[job].choice.job);
            dynamic_jobs += 1;
            if context.frontier.len() == 1 { break; }
            budget.check(Phase::Dynamic)?;
            context.remove_job(job, budget)?;
            context.refresh(candidate.effects.row_effects.iter().map(|e| e.row_index),
                jobs, rules, state, budget, diagnostics)?;
        }
        Ok(())
    })();

    match dynamic {
        Ok(()) => {}
        Err(error) if error.downcast_ref::<BudgetStop>().is_some() => {
            diagnostics.context_discarded = true;
            diagnostics.dynamic_stop = error.downcast_ref::<BudgetStop>().unwrap().0;
            diagnostics.termination = "completed_with_tail";
            match complete_tail(jobs, rules, state, order, budget, diagnostics) {
                Ok(()) => {}
                Err(error) if error.downcast_ref::<BudgetStop>().is_some() => {
                    diagnostics.termination = error.downcast_ref::<BudgetStop>().unwrap().0;
                }
                Err(error) => return Err(error),
            }
        }
        Err(error) => return Err(error),
    }
    Ok(())
}

/// Cooperative budget for ALL preparation/search/completion work. Individual
/// allocations, atomic state commits and final OMMX validation cannot be preempted;
/// validation time is reported separately. If preparation itself times out, no
/// partial baseline is returned. A tail timeout leaves remaining jobs unassigned,
/// explicitly incomplete, and never starts an unbounded "finish anyway" pass.
pub fn construct_with_time_limit(
    instance: &Instance, lifted: &LiftedModel<'_>, config: DynamicConfig, time_limit: f64,
) -> Result<DynamicResult> {
    let start = Instant::now();
    ensure!(time_limit.is_finite() && time_limit >= 0.0,
        "Dynamic construction time limit must be finite and nonnegative");
    ensure!(config.completion_reserve_fraction.is_finite()
        && config.completion_reserve_fraction >= 0.0
        && config.completion_reserve_fraction <= 1.0, "Invalid completion reserve fraction");
    let fraction = 1.0 - config.completion_reserve_fraction;
    let mut budget = Budget {
        start, seconds: time_limit, limit: config.max_work,
        dynamic_seconds: time_limit * fraction,
        dynamic_limit: ((config.max_work as f64) * fraction) as usize, used: 0, use_wall_clock: config.use_wall_clock,
    };
    let mut diagnostics = DynamicDiagnostics {
        termination: "completed", dynamic_stop: "none", ..Default::default()
    };
    budget.check(Phase::Total)?;
    let (rules, jobs, mut state) = prepare_construction_with_check(instance, lifted,
        &mut || budget.tick(Phase::Total))?;
    budget.check(Phase::Total)?;
    diagnostics.preparation_work = budget.used;
    diagnostics.preparation_seconds = start.elapsed().as_secs_f64();
    let mut order = Vec::new();

    run_prepared(&jobs, &rules, &mut state, config, &mut budget,
        &mut diagnostics, &mut order)?;
    diagnostics.work = budget.used;
    diagnostics.search_seconds = start.elapsed().as_secs_f64();
    let validation_start = Instant::now();
    let candidate = finish_construction(instance, lifted, &jobs, &rules, state,
        diagnostics.candidates_scored + diagnostics.completion_candidates_scored, order)?;
    if !candidate.diagnostics.complete
        && matches!(diagnostics.termination, "completed" | "completed_with_tail") {
        diagnostics.termination = "empty_effective_domain";
    }
    diagnostics.validation_seconds = validation_start.elapsed().as_secs_f64();
    diagnostics.elapsed_seconds = start.elapsed().as_secs_f64();
    Ok(DynamicResult { candidate, diagnostics })
}

/// Immutable preparation shared across a few objective-LNS attempts. No
/// LiveContext survives an attempt; its live domains always match that exterior.
pub(crate) struct SubsetReconstructor {
    rules: Vec<RowRule>,
    costs: HashMap<u64, f64>,
    sign: f64,
}

pub(crate) struct SubsetResult {
    /// Incomplete private states are discarded here, before any repair call.
    pub state: Option<HeuristicState>,
    pub diagnostics: DynamicDiagnostics,
}

impl SubsetReconstructor {
    pub(crate) fn new(instance: &Instance, lifted: &LiftedModel<'_>, deadline: Deadline) -> Result<Self> {
        deadline.check()?;
        ensure!(instance.objective().as_linear().is_some() && instance.removed_constraints().is_empty(),
            "Subset reconstruction requires the original linear model");
        let mut work = 0;
        let rules = row_rules_with_check(lifted, &mut || deadline.poll(&mut work))?;
        let mut costs = HashMap::<u64, f64>::new();
        for (id, coefficient) in instance.objective().linear_terms() {
            deadline.poll(&mut work)?;
            let value = costs.entry(id.into_inner()).or_default();
            *value += coefficient.into_inner();
            ensure!(value.is_finite(), "Non-finite reconstruction objective coefficient");
        }
        deadline.check()?;
        Ok(Self { rules, costs, sign: if instance.sense() == Sense::Minimize { 1.0 } else { -1.0 } })
    }

    pub(crate) fn cost(&self, id: u64) -> f64 { self.costs.get(&id).copied().unwrap_or(0.0) }

    /// The caller supplies a complete state from a validated feasible incumbent.
    /// Only released jobs enter the existing preparation and dynamic driver.
    /// Exterior binaries, selections, objective terms and loads stay in state.
    pub(crate) fn reconstruct_with_time_limit(&self, lifted: &LiftedModel<'_>,
        incumbent: &HeuristicState, released: &BTreeSet<i64>, config: DynamicConfig,
        time_limit: f64) -> Result<SubsetResult> {
        let start = Instant::now();
        ensure!(time_limit.is_finite() && time_limit >= 0.0, "Invalid reconstruction time limit");
        ensure!(config.completion_reserve_fraction.is_finite()
            && (0.0..=1.0).contains(&config.completion_reserve_fraction), "Invalid completion reserve");
        ensure!(!released.is_empty(), "Empty reconstruction subset");
        let fraction = 1.0 - config.completion_reserve_fraction;
        let mut budget = Budget { start, seconds: time_limit, limit: config.max_work,
            dynamic_seconds: time_limit * fraction,
            dynamic_limit: (config.max_work as f64 * fraction) as usize, used: 0,
            use_wall_clock: config.use_wall_clock };
        let mut diagnostics = DynamicDiagnostics { termination: "completed", dynamic_stop: "none",
            ..DynamicDiagnostics::default() };
        let prepared = (|| -> Result<_> {
            budget.check(Phase::Total)?;
            let mut choices = Vec::with_capacity(released.len());
            for &job in released {
                budget.tick(Phase::Total)?;
                choices.push(lifted.jobs().get(&job).context("Unknown released job")?);
            }
            let jobs = prepare_job_choices_with_check(lifted, choices.into_iter(), &self.costs,
                self.sign, &self.rules, &mut || budget.tick(Phase::Total))?;
            // Cloning is indivisible, but its work/time belongs to this attempt.
            budget.charge_commit(incumbent.assignment().entries.len()
                .saturating_add(incumbent.row_activities().len()).saturating_add(incumbent.selected().len()))?;
            let mut state = incumbent.clone();
            budget.check(Phase::Total)?;
            for job in &jobs {
                budget.tick(Phase::Total)?;
                let from = state.selected.get(&job.choice.job).copied().flatten()
                    .context("Subset reconstruction requires a complete incumbent")?;
                ensure!(job.domain.candidate(from.time) == Some(&from), "Invalid incumbent job start");
                state.values.entries.insert(from.variable_id, 0.0);
                state.selected.insert(job.choice.job, None);
                state.objective -= self.cost(from.variable_id);
                for effect in &lifted.candidate_effects(from.variable_id).context("Missing destruction effects")?.row_effects {
                    budget.tick(Phase::Total)?;
                    state.activities[effect.row_index] -= effect.coefficient;
                    ensure!(state.activities[effect.row_index].is_finite(), "Destruction activity overflow");
                }
            }
            ensure!(state.objective.is_finite(), "Destruction objective overflow");
            budget.check(Phase::Total)?;
            Ok((jobs, state))
        })();
        diagnostics.preparation_work = budget.used;
        diagnostics.preparation_seconds = start.elapsed().as_secs_f64();
        let (jobs, mut state) = match prepared {
            Ok(value) => value,
            Err(error) if error.downcast_ref::<BudgetStop>().is_some() => {
                diagnostics.dynamic_stop = error.downcast_ref::<BudgetStop>().unwrap().0;
                diagnostics.termination = "preparation_cutoff";
                diagnostics.work = budget.used;
                diagnostics.elapsed_seconds = start.elapsed().as_secs_f64();
                return Ok(SubsetResult { state: None, diagnostics });
            }
            Err(error) => return Err(error),
        };
        let mut order = Vec::new();
        run_prepared(&jobs, &self.rules, &mut state, config, &mut budget, &mut diagnostics, &mut order)?;
        let complete = released.iter().all(|job| state.selected[job].is_some());
        if !complete && matches!(diagnostics.termination, "completed" | "completed_with_tail") {
            diagnostics.termination = "incomplete_subset";
        }
        diagnostics.work = budget.used;
        diagnostics.search_seconds = start.elapsed().as_secs_f64();
        diagnostics.elapsed_seconds = start.elapsed().as_secs_f64();
        // Original-model validation belongs to LNS after its existing repair
        // pipeline. Construction diagnostics are not a feasibility certificate.
        Ok(SubsetResult { state: complete.then_some(state), diagnostics })
    }
}
