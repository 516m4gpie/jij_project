//! Bounded, conflict-directed multi-job repair before restricted exact reopt.
//!
//! A branch relocates a job, then follows unresolved rows in the CUMULATIVE
//! hypothetical schedule. Intermediate states may be worse; only a strictly
//! improving complete transaction reaches HeuristicState. Jobs move once per
//! branch, so swaps/cycles of occupied slots work without reversing decisions.
//! Weighted rows can eject several occupants on successive levels. There is no
//! Cartesian enumeration of arbitrary job tuples and no LP/model rebuild.
//!
//! Effective JobDomains and canonical CandidateEffects are authoritative.
//! Semantic views guide ordering; cached contribution ranges guide discovery.
//! Neither replaces the canonical row/whole-model feasibility checks.
//! Generic rows participate in scoring and propagation as well. Search failure
//! is a bounded-neighborhood outcome, never an infeasibility certificate.
use crate::{
    bnb::{self, FEASIBILITY_TOL},
    constructive::HeuristicState,
    lifted::{LiftedModel, StartCandidate},
    search_budget::Deadline,
};
use anyhow::{Context, Result, ensure};
use ommx::{Equality, Instance, Sense};
use serde_json::{Value, json};
use std::{
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet, HashMap},
    time::Instant,
};

const IMPROVEMENT_EPS: f64 = 1.0e-12;
type Relocation = (i64, StartCandidate, StartCandidate);

#[derive(Debug, Clone, Copy)]
pub struct ChainRepairConfig {
    pub max_chains: usize,
    pub max_attempts: usize,
    /// Iterative widening: 4, 8, 16 distinct moved jobs by default.
    pub initial_chain_jobs: usize,
    pub max_chain_jobs: usize,
    pub beam_width: usize,
    /// Preserve different first relocations in the beam.
    pub max_paths_per_anchor: usize,
    pub max_rows_per_node: usize,
    pub max_jobs_per_row: usize,
    pub max_targets_per_job: usize,
    pub max_seed_rows: usize,
    pub max_expansions_per_attempt: usize,
    pub max_seen_states: usize,
    pub max_path_rows: usize,
    /// Bound lazy row-cache storage plus a row currently being prepared.
    pub max_cached_job_rows: usize,
    /// Sum of normalized increases relative to the committed center. Temporary
    /// damage has its own cap even if other rows compensate for it.
    pub max_violation_excursion: f64,
    pub max_worsened_rows: usize,
    /// Covers setup, scans, scoring, sparse copies, beam maintenance and commits.
    pub max_work: usize,
    /// Time/work held back to commit a completed path and validate an incumbent.
    pub validation_reserve_fraction: f64,
}

impl Default for ChainRepairConfig {
    fn default() -> Self {
        Self {
            max_chains: 128, max_attempts: 192,
            initial_chain_jobs: 4, max_chain_jobs: 32,
            beam_width: 8, max_paths_per_anchor: 2,
            max_rows_per_node: 3, max_jobs_per_row: 8, max_targets_per_job: 3,
            max_seed_rows: 32, max_expansions_per_attempt: 512,
            max_seen_states: 4096, max_path_rows: 4096,
            max_cached_job_rows: 250_000,
            max_violation_excursion: 4.0, max_worsened_rows: 32,
            max_work: 100_000_000, validation_reserve_fraction: 0.10,
        }
    }
}

#[derive(Debug, Default)]
pub struct ChainRepairDiagnostics {
    pub termination: &'static str,
    pub initial_violated_rows: Option<usize>,
    pub final_violated_rows: Option<usize>,
    pub initial_normalized_violation: Option<f64>,
    pub final_normalized_violation: Option<f64>,
    pub initial_objective: f64,
    pub final_objective: f64,
    pub final_feasible: bool,
    pub attempts: usize,
    pub accepted_chains: usize,
    pub accepted_multi_job_chains: usize,
    pub moved_jobs: usize,
    pub longest_accepted_chain: usize,
    pub deepest_path: usize,
    pub depth_cap_reached: usize,
    pub nodes_expanded: usize,
    pub candidates_scored: usize,
    pub duplicate_states: usize,
    pub paths_pruned: usize,
    pub expansion_limit_hits: usize,
    pub seen_limit_hits: usize,
    pub improving_paths_saved: usize,
    pub improving_nodes_expanded: usize,
    pub discovery_calls: usize,
    pub discovery_jobs_checked: usize,
    pub discovery_work: usize,
    pub discovery_seconds: f64,
    pub contribution_cache_hits: usize,
    pub contribution_cache_misses: usize,
    pub contribution_cache_rows: usize,
    pub contribution_cache_entries: usize,
    pub contribution_cache_terms_scanned: usize,
    pub work: usize,
    pub setup_work: usize,
    pub setup_seconds: f64,
    pub search_seconds: f64,
    pub validation_seconds: f64,
    pub elapsed_seconds: f64,
    pub validation_error: Option<String>,
}

impl ChainRepairDiagnostics {
    pub fn to_json(&self) -> Value {
        json!({
            "policy": "bounded_propagating_chains", "termination": self.termination,
            "initial_violated_rows": self.initial_violated_rows,
            "final_violated_rows": self.final_violated_rows,
            "initial_normalized_violation": self.initial_normalized_violation,
            "final_normalized_violation": self.final_normalized_violation,
            "initial_objective": self.initial_objective, "final_objective": self.final_objective,
            "final_feasible": self.final_feasible, "attempts": self.attempts,
            "accepted_chains": self.accepted_chains,
            "accepted_multi_job_chains": self.accepted_multi_job_chains,
            "moved_jobs": self.moved_jobs, "longest_accepted_chain": self.longest_accepted_chain,
            "deepest_path": self.deepest_path, "depth_cap_reached": self.depth_cap_reached,
            "nodes_expanded": self.nodes_expanded, "candidates_scored": self.candidates_scored,
            "duplicate_states": self.duplicate_states, "paths_pruned": self.paths_pruned,
            "expansion_limit_hits": self.expansion_limit_hits, "seen_limit_hits": self.seen_limit_hits,
            "improving_paths_saved": self.improving_paths_saved,
            "improving_nodes_expanded": self.improving_nodes_expanded,
            "discovery_calls": self.discovery_calls,
            "discovery_jobs_checked": self.discovery_jobs_checked,
            "discovery_work": self.discovery_work, "discovery_seconds": self.discovery_seconds,
            "contribution_cache_hits": self.contribution_cache_hits,
            "contribution_cache_misses": self.contribution_cache_misses,
            "contribution_cache_rows": self.contribution_cache_rows,
            "contribution_cache_entries": self.contribution_cache_entries,
            "contribution_cache_terms_scanned": self.contribution_cache_terms_scanned,
            "work": self.work, "setup_work": self.setup_work,
            "setup_seconds": self.setup_seconds, "search_seconds": self.search_seconds,
            "validation_seconds": self.validation_seconds, "elapsed_seconds": self.elapsed_seconds,
            "validation_error": self.validation_error,
        })
    }
}

#[derive(Debug)]
struct Stop(&'static str);
impl std::fmt::Display for Stop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str(self.0) }
}
impl std::error::Error for Stop {}

struct Budget {
    deadline: Deadline,
    finish_deadline: Deadline,
    work: usize,
    search_limit: usize,
    limit: usize,
}
impl Budget {
    fn check(&self) -> Result<()> {
        if self.deadline.remaining() <= 0.0 { return Err(Stop("time_limit").into()); }
        if self.work >= self.search_limit { return Err(Stop("work_limit").into()); }
        Ok(())
    }
    fn charge(&mut self, amount: usize) -> Result<()> {
        if amount > self.search_limit.saturating_sub(self.work) { return Err(Stop("work_limit").into()); }
        let previous = self.work;
        self.work += amount;
        // No unbounded coefficient/domain scan between clock checks.
        if previous / 128 != self.work / 128 || amount == 0 { self.check()?; }
        Ok(())
    }
    fn charge_finish(&mut self, amount: usize) -> Result<()> {
        if self.finish_deadline.remaining() <= 0.0 { return Err(Stop("time_limit").into()); }
        if amount > self.limit.saturating_sub(self.work) { return Err(Stop("work_limit").into()); }
        self.work += amount;
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Metric { scale: f64, priority: u8 }

#[derive(Clone, Copy)]
struct Contribution {
    job: i64,
    selected: f64,
    min: f64,
    max: f64,
    options: usize,
}

struct ContributionAccumulator {
    range: Contribution,
    selected_id: u64,
    present_options: usize,
}

struct ContextData {
    metrics: Vec<Metric>,
    /// Build only requested rows, once per phase. Entries are sorted by job.
    /// Extrema are immutable; selected coefficients are refreshed on commits.
    contributions: HashMap<usize, Vec<Contribution>>,
    cached_job_rows: usize,
    costs: HashMap<u64, f64>,
    objective_sign: f64,
    total: f64,
    violated: BTreeSet<usize>,
}

fn raw_violation(lifted: &LiftedModel<'_>, row: usize, activity: f64) -> f64 {
    let r = &lifted.structure().rows[row];
    let gap = activity - r.rhs;
    let raw = if r.equality == Equality::EqualToZero { gap.abs() } else { gap.max(0.0) };
    if raw > FEASIBILITY_TOL { raw } else { 0.0 }
}

impl ContextData {
    fn build(instance: &Instance, lifted: &LiftedModel<'_>, state: &HeuristicState,
        budget: &mut Budget) -> Result<Self> {
        budget.check()?;
        ensure!(instance.removed_constraints().is_empty() && instance.objective().as_linear().is_some(),
            "Chain repair requires an untransformed linear model");
        ensure!(state.row_activities().len() == lifted.structure().rows.len(), "Chain activity size mismatch");
        let mut ctx = Self {
            metrics: Vec::new(), contributions: HashMap::new(), cached_job_rows: 0,
            costs: HashMap::new(),
            objective_sign: if instance.sense() == Sense::Minimize { 1.0 } else { -1.0 },
            total: 0.0, violated: BTreeSet::new(),
        };
        for (r, row) in lifted.structure().rows.iter().enumerate() {
            budget.charge(1)?;
            let mut scale = row.rhs.abs();
            for &(_, a) in &row.terms { budget.charge(1)?; scale = scale.max(a.abs()); }
            if scale == 0.0 { scale = 1.0; }
            let priority = if lifted.conflict_group(r).is_some() { 0 }
                else if lifted.cumulative_checkpoint(r).is_some() { 1 }
                else if lifted.resource_slot(r).is_some() { 2 }
                else if lifted.capacity_view(r).is_some() { 3 } else { 4 };
            ctx.metrics.push(Metric { scale, priority });
            let activity = state.row_activities()[r];
            ensure!(activity.is_finite(), "Non-finite chain seed activity");
            let v = raw_violation(lifted, r, activity);
            if v > 0.0 { ctx.violated.insert(r); ctx.total += v / scale; }
        }
        for (&job, choice) in lifted.jobs() {
            budget.charge(1)?;
            let selected = state.selected().get(&job).copied().flatten()
                .context("Chain repair needs a complete lifted assignment")?;
            let domain = lifted.job_domain(job).context("Missing chain job domain")?;
            ensure!(domain.candidate(selected.time) == Some(&selected), "Invalid chain seed start");
            // Verify completeness/ownership once, without scanning all starts in
            // every inner-loop move. Unlifted variables remain at their seed values.
            for &id in &choice.variable_ids {
                budget.charge(1)?;
                let expected = if id == selected.variable_id { 1.0 } else { 0.0 };
                ensure!(state.assignment().entries.get(&id).copied() == Some(expected),
                    "Inconsistent chain seed job assignment");
            }
        }
        for (id, coefficient) in instance.objective().linear_terms() {
            budget.charge(1)?;
            let cost = ctx.costs.entry(id.into_inner()).or_insert(0.0);
            *cost += coefficient.into_inner();
            ensure!(cost.is_finite(), "Non-finite chain objective coefficient");
        }
        ensure!(ctx.total.is_finite() && state.objective().is_finite(), "Non-finite chain seed score");
        budget.check()?;
        Ok(ctx)
    }

    fn cache_row(&mut self, state: &HeuristicState, lifted: &LiftedModel<'_>, row: usize,
        config: ChainRepairConfig, budget: &mut Budget, stats: &mut ChainRepairDiagnostics) -> Result<()> {
        budget.charge(1)?;
        if self.contributions.contains_key(&row) {
            stats.contribution_cache_hits += 1;
            return Ok(());
        }
        stats.contribution_cache_misses += 1;
        let mut jobs = BTreeMap::<i64, ContributionAccumulator>::new();
        // Traverse this canonical row once, NOT every job's whole domain. Count
        // its effective nonzero options so missing row coefficients supply zero
        // only when an actual effective option is absent from the row.
        for &(id, coefficient) in &lifted.structure().rows[row].terms {
            budget.charge(1)?;
            stats.contribution_cache_terms_scanned += 1;
            let Some(start) = lifted.structure().job_starts.get(&id) else { continue; };
            let Some(domain) = lifted.job_domain(start.job) else { continue; };
            if domain.effective_available.len() <= 1
                || domain.candidate(start.time).is_none_or(|c| c.variable_id != id) { continue; }
            if !jobs.contains_key(&start.job) {
                if jobs.len() >= config.max_cached_job_rows.saturating_sub(self.cached_job_rows) {
                    return Err(Stop("cache_limit").into());
                }
                let from = state.selected().get(&start.job).copied().flatten()
                    .context("Unassigned contribution-cache job")?;
                jobs.insert(start.job, ContributionAccumulator {
                    range: Contribution { job: start.job, selected: 0.0,
                        min: coefficient, max: coefficient, options: domain.effective_available.len() },
                    selected_id: from.variable_id, present_options: 0,
                });
            }
            let entry = jobs.get_mut(&start.job).unwrap();
            entry.present_options += 1;
            entry.range.min = entry.range.min.min(coefficient);
            entry.range.max = entry.range.max.max(coefficient);
            if id == entry.selected_id { entry.range.selected = coefficient; }
        }
        let mut ranges = Vec::new();
        for (_, mut entry) in jobs {
            budget.charge(1)?;
            if entry.present_options < entry.range.options {
                entry.range.min = entry.range.min.min(0.0);
                entry.range.max = entry.range.max.max(0.0);
            }
            // Constant contributions cannot repair this row under any branch.
            if entry.range.min < entry.range.max { ranges.push(entry.range); }
        }
        budget.check()?;
        self.cached_job_rows += ranges.len();
        self.contributions.insert(row, ranges);
        stats.contribution_cache_rows = self.contributions.len();
        stats.contribution_cache_entries = self.cached_job_rows;
        // Incomplete preparations never reach the cache.
        Ok(())
    }

    fn update_cached_selection(&mut self, row: usize, job: i64, selected: f64) {
        if let Some(entries) = self.contributions.get_mut(&row) {
            if let Ok(i) = entries.binary_search_by_key(&job, |entry| entry.job) {
                entries[i].selected = selected;
            }
        }
    }
}

// Stable seeded tie diversification, independent of HashMap traversal order.
fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

fn keep_best<T>(items: &mut Vec<T>, value: T, cap: usize,
    compare: impl Fn(&T, &T) -> Ordering, budget: &mut Budget) -> Result<()> {
    budget.charge(items.len() + 1)?;
    let at = items.iter().position(|old| compare(&value, old).is_lt()).unwrap_or(items.len());
    if at < cap { items.insert(at, value); items.truncate(cap); }
    Ok(())
}

#[derive(Clone, Default)]
struct Path {
    moves: Vec<Relocation>,
    /// Full chain's delta from the CURRENT committed seed; never just last move.
    delta: BTreeMap<usize, f64>,
    total: f64,
    violated: usize,
    debt: f64,
    worsened_rows: usize,
    objective_delta: f64,
    tie: u64,
}
impl Path {
    fn compare(&self, other: &Self, sign: f64) -> Ordering {
        // Feasibility wins even if summing tiny normalized penalties leaves a
        // few ulps of cancellation in the cached scalar score.
        (self.violated != 0).cmp(&(other.violated != 0))
            .then_with(|| self.total.total_cmp(&other.total))
            .then_with(|| self.violated.cmp(&other.violated))
            .then_with(|| self.debt.total_cmp(&other.debt))
            .then_with(|| (sign * self.objective_delta).total_cmp(&(sign * other.objective_delta)))
            .then_with(|| self.tie.cmp(&other.tie))
    }
    fn moved(&self, job: i64) -> bool { self.moves.iter().any(|m| m.0 == job) }
    fn anchor(&self) -> (i64, u64) { (self.moves[0].0, self.moves[0].2.variable_id) }
}

#[derive(Clone, Copy)]
struct Target { row: usize, debt: f64, severity: f64, priority: u8, tie: u64 }
fn target_compare(a: &Target, b: &Target) -> Ordering {
    // First discharge damage created by the path, then residual bottlenecks.
    b.debt.total_cmp(&a.debt).then_with(|| b.severity.total_cmp(&a.severity))
        .then_with(|| a.priority.cmp(&b.priority)).then_with(|| a.tie.cmp(&b.tie))
        .then_with(|| a.row.cmp(&b.row))
}

fn target_rows(state: &HeuristicState, lifted: &LiftedModel<'_>, ctx: &ContextData,
    path: &Path, root: usize, cap: usize, salt: u64, budget: &mut Budget) -> Result<Vec<Target>> {
    if path.moves.is_empty() {
        return Ok(vec![Target { row: root, debt: 0.0,
            severity: raw_violation(lifted, root, state.row_activities()[root]) / ctx.metrics[root].scale,
            priority: ctx.metrics[root].priority, tie: 0 }]);
    }
    let mut rows = Vec::new();
    for (&r, &d) in &path.delta {
        budget.charge(1)?;
        let base = state.row_activities()[r];
        let raw = raw_violation(lifted, r, base + d);
        if raw == 0.0 { continue; }
        let metric = ctx.metrics[r];
        let target = Target { row: r, severity: raw / metric.scale,
            debt: (raw - raw_violation(lifted, r, base)).max(0.0) / metric.scale,
            priority: metric.priority, tie: mix(salt ^ r as u64) };
        keep_best(&mut rows, target, cap, target_compare, budget)?;
    }
    Ok(rows)
}

#[derive(Clone, Copy)]
struct JobRank { job: i64, gain: f64, options: usize, tie: u64 }
fn job_compare(a: &JobRank, b: &JobRank) -> Ordering {
    b.gain.total_cmp(&a.gain).then_with(|| b.options.cmp(&a.options))
        .then_with(|| a.tie.cmp(&b.tie)).then_with(|| a.job.cmp(&b.job))
}

fn candidate_jobs(state: &HeuristicState, lifted: &LiftedModel<'_>, ctx: &mut ContextData,
    path: &Path, row: usize, config: ChainRepairConfig, salt: u64, budget: &mut Budget,
    stats: &mut ChainRepairDiagnostics) -> Result<Vec<JobRank>> {
    let started = Instant::now();
    let work_before = budget.work;
    stats.discovery_calls += 1;
    let result = (|| -> Result<Vec<JobRank>> {
        ctx.cache_row(state, lifted, row, config, budget, stats)?;
        let mut jobs = Vec::new();
        let activity = state.row_activities()[row] + path.delta.get(&row).copied().unwrap_or(0.0);
        let original = &lifted.structure().rows[row];
        let before = raw_violation(lifted, row, activity);
        for entry in &ctx.contributions[&row] {
            budget.charge(path.moves.len() + 1)?;
            stats.discovery_jobs_checked += 1;
            if path.moved(entry.job) { continue; }
            // Moved jobs are tabu. Every remaining job still has its committed
            // contribution, even though the ROW activity includes the whole path.
            let lower = activity + (entry.min - entry.selected);
            let upper = activity + (entry.max - entry.selected);
            ensure!(lower.is_finite() && upper.is_finite(), "Chain contribution interval overflow");
            let best_activity = if original.equality == Equality::EqualToZero {
                // This interval can contain unattainable values for a discrete
                // domain. It is an optimistic ranking bound, not a feasible move.
                // In particular, do not test only endpoints: an interior option
                // can relieve an equality even when both endpoints overshoot.
                original.rhs.clamp(lower, upper)
            } else { lower };
            let gain = before - raw_violation(lifted, row, best_activity);
            if gain <= IMPROVEMENT_EPS { continue; }
            keep_best(&mut jobs, JobRank { job: entry.job, gain, options: entry.options,
                tie: mix(salt ^ entry.job as u64) }, config.max_jobs_per_row, job_compare, budget)?;
        }
        Ok(jobs)
    })();
    // Include interrupted cache preparations/scans in diagnostics too.
    stats.discovery_work += budget.work - work_before;
    stats.discovery_seconds += started.elapsed().as_secs_f64();
    result
}

#[derive(Clone)]
struct Proposal { movement: Relocation, deltas: Vec<(usize, f64)>, score: Path }

fn score_move(state: &HeuristicState, lifted: &LiftedModel<'_>, ctx: &ContextData,
    path: &Path, target: usize, movement: Relocation, config: ChainRepairConfig,
    salt: u64, budget: &mut Budget, stats: &mut ChainRepairDiagnostics) -> Result<Option<Proposal>> {
    let (_, from, to) = movement;
    let old = lifted.candidate_effects(from.variable_id).context("Missing chain source effects")?;
    let new = lifted.candidate_effects(to.variable_id).context("Missing chain destination effects")?;
    let target_before = state.row_activities()[target] + path.delta.get(&target).copied().unwrap_or(0.0);
    let target_delta = new.effect_on_row(target).unwrap_or(0.0) - old.effect_on_row(target).unwrap_or(0.0);
    let target_after = state.row_activities()[target]
        + (path.delta.get(&target).copied().unwrap_or(0.0) + target_delta);
    ensure!(target_after.is_finite(), "Chain target activity overflow");
    // Local causal relief is required; GLOBAL improvement is not required here.
    if raw_violation(lifted, target, target_after)
        >= raw_violation(lifted, target, target_before) - IMPROVEMENT_EPS { return Ok(None); }
    stats.candidates_scored += 1;
    let mut score = Path { total: path.total, violated: path.violated, debt: path.debt,
        worsened_rows: path.worsened_rows,
        objective_delta: path.objective_delta + ctx.costs.get(&to.variable_id).copied().unwrap_or(0.0)
            - ctx.costs.get(&from.variable_id).copied().unwrap_or(0.0),
        tie: mix(salt ^ to.variable_id ^ path.tie), ..Path::default() };
    let mut deltas = Vec::new();
    let (mut i, mut j, mut added_rows) = (0, 0, 0);
    // Merge sorted effects once; do not rescan canonical coefficient rows or
    // allocate/copy a whole assignment per speculative candidate.
    while i < old.row_effects.len() || j < new.row_effects.len() {
        budget.charge(1)?;
        let r = match (old.row_effects.get(i), new.row_effects.get(j)) {
            (Some(a), Some(b)) => a.row_index.min(b.row_index),
            (Some(a), None) => a.row_index, (None, Some(b)) => b.row_index,
            (None, None) => break,
        };
        let mut d = 0.0;
        if old.row_effects.get(i).is_some_and(|e| e.row_index == r) { d -= old.row_effects[i].coefficient; i += 1; }
        if new.row_effects.get(j).is_some_and(|e| e.row_index == r) { d += new.row_effects[j].coefficient; j += 1; }
        if d == 0.0 { continue; }
        let base = state.row_activities()[r];
        let prior_delta = path.delta.get(&r).copied().unwrap_or(0.0);
        let before = base + prior_delta;
        // Use precisely the same summation order as extend/target_rows, including
        // near-tolerance generic rows, so violation counters stay consistent.
        let after = base + (prior_delta + d);
        ensure!(after.is_finite(), "Chain activity overflow");
        let v0 = raw_violation(lifted, r, base);
        let v1 = raw_violation(lifted, r, before);
        let v2 = raw_violation(lifted, r, after);
        score.total += (v2 - v1) / ctx.metrics[r].scale;
        if v1 > 0.0 { score.violated -= 1; }
        if v2 > 0.0 { score.violated += 1; }
        score.debt += ((v2 - v0).max(0.0) - (v1 - v0).max(0.0)) / ctx.metrics[r].scale;
        if v1 > v0 + FEASIBILITY_TOL { score.worsened_rows -= 1; }
        if v2 > v0 + FEASIBILITY_TOL { score.worsened_rows += 1; }
        if !path.delta.contains_key(&r) { added_rows += 1; }
        deltas.push((r, d));
    }
    ensure!(score.total.is_finite() && score.debt.is_finite() && score.objective_delta.is_finite(),
        "Non-finite chain score");
    if path.delta.len().saturating_add(added_rows) > config.max_path_rows
        || score.debt > config.max_violation_excursion + IMPROVEMENT_EPS
        || score.worsened_rows > config.max_worsened_rows {
        stats.paths_pruned += 1;
        return Ok(None);
    }
    Ok(Some(Proposal { movement, deltas, score }))
}

fn extend(path: &Path, proposal: Proposal, finishing: bool, budget: &mut Budget) -> Result<Path> {
    let work = path.delta.len() + path.moves.len() + proposal.deltas.len();
    if finishing { budget.charge_finish(work)?; } else { budget.charge(work)?; }
    let mut child = proposal.score;
    child.delta = path.delta.clone();
    child.moves = path.moves.clone();
    child.moves.push(proposal.movement);
    for (r, d) in proposal.deltas { *child.delta.entry(r).or_default() += d; }
    // Retain zero deltas: keys are the bounded set of rows ever touched. This
    // makes residual/root requests and cap accounting independent of roundoff.
    Ok(child)
}

fn offer_path(pool: &mut Vec<Path>, child: Path, ctx: &ContextData,
    config: ChainRepairConfig, budget: &mut Budget, stats: &mut ChainRepairDiagnostics) -> Result<()> {
    budget.charge(pool.len() * 2 + 1)?;
    let anchor = child.anchor();
    let count = pool.iter().filter(|p| p.anchor() == anchor).count();
    if count >= config.max_paths_per_anchor {
        let worst = pool.iter().enumerate().filter(|(_, p)| p.anchor() == anchor)
            .max_by(|(_, a), (_, b)| a.compare(b, ctx.objective_sign)).map(|(i, _)| i).unwrap();
        stats.paths_pruned += 1;
        if !child.compare(&pool[worst], ctx.objective_sign).is_lt() { return Ok(()); }
        pool.remove(worst);
    }
    if pool.len() >= config.beam_width { stats.paths_pruned += 1; }
    keep_best(pool, child, config.beam_width, |a, b| a.compare(b, ctx.objective_sign), budget)
}

fn search_chain(state: &HeuristicState, lifted: &LiftedModel<'_>, ctx: &mut ContextData,
    root: usize, depth_cap: usize, config: ChainRepairConfig, salt: u64,
    budget: &mut Budget, stats: &mut ChainRepairDiagnostics) -> Result<Option<Path>> {
    let mut best = None;
    let result = explore_chain(state, lifted, ctx, root, depth_cap, config, salt, budget, stats, &mut best);
    match result {
        Ok(()) => Ok(best),
        // Preserve a completed improving transaction if scoring another sibling
        // hit the search cutoff. Its commit uses the separate finishing reserve.
        Err(error) if error.downcast_ref::<Stop>().is_some() && best.is_some() => Ok(best),
        Err(error) => Err(error),
    }
}

fn explore_chain(state: &HeuristicState, lifted: &LiftedModel<'_>, ctx: &mut ContextData,
    root: usize, depth_cap: usize, config: ChainRepairConfig, salt: u64,
    budget: &mut Budget, stats: &mut ChainRepairDiagnostics, best: &mut Option<Path>) -> Result<()> {
    let mut frontier = vec![Path { total: ctx.total, violated: ctx.violated.len(), ..Path::default() }];
    let mut seen = BTreeSet::<Vec<(i64, u64)>>::new();
    let mut expansions = 0;
    for depth in 0..depth_cap {
        budget.check()?;
        let mut next = Vec::new();
        for parent in &frontier {
            if expansions >= config.max_expansions_per_attempt {
                stats.expansion_limit_hits += 1;
                return Ok(());
            }
            expansions += 1; stats.nodes_expanded += 1;
            if !parent.moves.is_empty() && parent.total < ctx.total - IMPROVEMENT_EPS {
                stats.improving_nodes_expanded += 1;
            }
            let targets = target_rows(state, lifted, ctx, parent, root, config.max_rows_per_node, salt, budget)?;
            for target in targets {
                let jobs = candidate_jobs(state, lifted, ctx, parent, target.row,
                    config, salt, budget, stats)?;
                for rank in jobs {
                    let from = state.selected()[&rank.job].context("Unassigned chain source")?;
                    let domain = lifted.job_domain(rank.job).context("Missing chain source domain")?;
                    let mut options = Vec::new();
                    for &to in &domain.effective_available {
                        budget.charge(1)?;
                        if to == from { continue; }
                        if let Some(p) = score_move(state, lifted, ctx, parent, target.row,
                            (rank.job, from, to), config, salt, budget, stats)? {
                            if p.score.violated == 0 {
                                let child = extend(parent, p, true, budget)?;
                                stats.deepest_path = stats.deepest_path.max(child.moves.len());
                                *best = Some(child);
                                stats.improving_paths_saved += 1;
                                return Ok(());
                            }
                            if p.score.total < ctx.total - IMPROVEMENT_EPS
                                && best.as_ref().is_none_or(|old| p.score.compare(old, ctx.objective_sign).is_lt()) {
                                // Save a fallback now, but retain the proposal for
                                // the next beam too: its continuation may be feasible.
                                budget.charge_finish(p.deltas.len())?;
                                let child = extend(parent, p.clone(), true, budget)?;
                                stats.deepest_path = stats.deepest_path.max(child.moves.len());
                                *best = Some(child);
                                stats.improving_paths_saved += 1;
                            }
                            keep_best(&mut options, p, config.max_targets_per_job,
                                |a, b| a.score.compare(&b.score, ctx.objective_sign), budget)?;
                        }
                    }
                    for proposal in options {
                        let child = extend(parent, proposal, false, budget)?;
                        stats.deepest_path = stats.deepest_path.max(child.moves.len());
                        budget.charge(child.moves.len() * child.moves.len() + 1)?;
                        let mut key: Vec<_> = child.moves.iter().map(|m| (m.0, m.2.variable_id)).collect();
                        key.sort_unstable();
                        if seen.contains(&key) { stats.duplicate_states += 1; continue; }
                        if seen.len() >= config.max_seen_states {
                            stats.seen_limit_hits += 1;
                            return Ok(());
                        }
                        seen.insert(key);
                        offer_path(&mut next, child, ctx, config, budget, stats)?;
                    }
                }
            }
        }
        // Keep the best fallback across ALL depths. Both improving and worsening
        // prefixes remain eligible for the next beam under the same caps.
        if next.is_empty() { return Ok(()); }
        if depth + 1 == depth_cap { stats.depth_cap_reached += 1; }
        frontier = next;
    }
    Ok(())
}

fn commit(state: &mut HeuristicState, lifted: &LiftedModel<'_>, ctx: &mut ContextData,
    path: &Path, budget: &mut Budget, stats: &mut ChainRepairDiagnostics) -> Result<bool> {
    budget.charge_finish(0)?;
    // Recompute the transaction score from its complete sparse union, eliminating
    // cancellation from parent-by-parent scores before deciding to mutate state.
    let mut total = ctx.total;
    let mut violated = ctx.violated.len();
    for (&r, &d) in &path.delta {
        budget.charge_finish(1)?;
        let before = raw_violation(lifted, r, state.row_activities()[r]);
        let after = raw_violation(lifted, r, state.row_activities()[r] + d);
        total += (after - before) / ctx.metrics[r].scale;
        if before > 0.0 { violated -= 1; }
        if after > 0.0 { violated += 1; }
    }
    ensure!(total.is_finite(), "Non-finite committed chain score");
    if violated != 0 && total >= ctx.total - IMPROVEMENT_EPS { return Ok(false); }
    let mut incidence_work = 0_usize;
    for &(_, from, to) in &path.moves {
        for id in [from.variable_id, to.variable_id] {
            incidence_work = incidence_work.saturating_add(lifted.candidate_effects(id)
                .context("Missing commit effects")?.row_effects.len());
        }
    }
    // Atomic mutation + cache maintenance cannot be interrupted halfway. Charge
    // their bounded work before entering, just as in dynamic construction.
    budget.charge_finish(incidence_work.saturating_mul(8).saturating_add(path.delta.len() * 2))?;
    state.move_selections(lifted, &path.moves, path.objective_delta)?;
    // Extrema depend only on immutable effective domains and survive commits.
    // Update only cached rows touched by each moved job; do not rebuild caches.
    for &(job, from, to) in &path.moves {
        let old = lifted.candidate_effects(from.variable_id).unwrap();
        let new = lifted.candidate_effects(to.variable_id).unwrap();
        for e in old.row_effects.iter().chain(new.row_effects.iter()) {
            ctx.update_cached_selection(e.row_index, job, new.effect_on_row(e.row_index).unwrap_or(0.0));
        }
    }
    for &r in path.delta.keys() {
        if raw_violation(lifted, r, state.row_activities()[r]) > 0.0 { ctx.violated.insert(r); }
        else { ctx.violated.remove(&r); }
    }
    ctx.total = if ctx.violated.is_empty() { 0.0 } else { total.max(0.0) };
    stats.accepted_chains += 1;
    stats.accepted_multi_job_chains += usize::from(path.moves.len() > 1);
    stats.moved_jobs += path.moves.len();
    stats.longest_accepted_chain = stats.longest_accepted_chain.max(path.moves.len());
    Ok(true)
}

fn run_search(state: &mut HeuristicState, lifted: &LiftedModel<'_>, ctx: &mut ContextData,
    config: ChainRepairConfig, seed: u64, budget: &mut Budget,
    stats: &mut ChainRepairDiagnostics) -> Result<&'static str> {
    let mut depth_cap = config.initial_chain_jobs;
    let mut round = 0_u64;
    loop {
        budget.check()?;
        if ctx.violated.is_empty() { return Ok("candidate_feasible"); }
        if stats.accepted_chains >= config.max_chains { return Ok("chain_limit"); }
        if stats.attempts >= config.max_attempts { return Ok("attempt_limit"); }
        let salt = mix(seed ^ round);
        let mut roots = Vec::new();
        for &r in &ctx.violated {
            budget.charge(1)?;
            let target = Target { row: r, debt: 0.0,
                severity: raw_violation(lifted, r, state.row_activities()[r]) / ctx.metrics[r].scale,
                priority: ctx.metrics[r].priority, tie: mix(salt ^ r as u64) };
            keep_best(&mut roots, target, config.max_seed_rows, target_compare, budget)?;
        }
        let mut changed = false;
        for root in roots {
            budget.check()?;
            if stats.attempts >= config.max_attempts { return Ok("attempt_limit"); }
            stats.attempts += 1;
            if let Some(path) = search_chain(state, lifted, ctx, root.row, depth_cap, config,
                salt ^ root.row as u64, budget, stats)? {
                if commit(state, lifted, ctx, &path, budget, stats)? {
                    changed = true;
                    // Seed-relative paths/frontiers cannot survive a commit.
                    break;
                }
            }
        }
        round = round.wrapping_add(1);
        if changed { depth_cap = config.initial_chain_jobs; }
        else if depth_cap < config.max_chain_jobs {
            depth_cap = depth_cap.saturating_mul(2).min(config.max_chain_jobs);
        } else { return Ok("neighborhood_exhausted"); }
    }
}

/// Mutates only through complete, improving transactions. On budget exhaustion
/// the last committed state remains usable as an INFEASIBLE reopt center. On an
/// error it likewise remains structurally complete; callers must not call it an
/// incumbent without final_feasible. Setup shares the phase clock/work cap.
pub fn repair_with_time_limit(instance: &Instance, lifted: &LiftedModel<'_>,
    state: &mut HeuristicState, config: ChainRepairConfig, time_limit: f64,
    seed: u64) -> Result<ChainRepairDiagnostics> {
    let start = Instant::now();
    ensure!(time_limit.is_finite() && time_limit >= 0.0, "Invalid chain time limit");
    ensure!((1..=32).contains(&config.max_chain_jobs)
        && (1..=config.max_chain_jobs).contains(&config.initial_chain_jobs)
        && (1..=64).contains(&config.beam_width)
        && (1..=config.beam_width).contains(&config.max_paths_per_anchor)
        && (1..=8).contains(&config.max_rows_per_node)
        && (1..=64).contains(&config.max_jobs_per_row)
        && (1..=16).contains(&config.max_targets_per_job)
        && config.max_seed_rows > 0 && config.max_path_rows > 0 && config.max_cached_job_rows > 0
        && config.max_seen_states > 0 && config.max_expansions_per_attempt > 0,
        "Invalid chain neighborhood limits");
    ensure!(config.max_violation_excursion.is_finite() && config.max_violation_excursion >= 0.0
        && config.validation_reserve_fraction.is_finite()
        && (0.0..1.0).contains(&config.validation_reserve_fraction), "Invalid chain budget/score limits");
    let mut stats = ChainRepairDiagnostics { termination: "setup",
        initial_objective: state.objective(), final_objective: state.objective(),
        ..ChainRepairDiagnostics::default() };
    let mut budget = Budget {
        deadline: Deadline::new(start, time_limit * (1.0 - config.validation_reserve_fraction)),
        finish_deadline: Deadline::new(start, time_limit), work: 0,
        search_limit: (config.max_work as f64 * (1.0 - config.validation_reserve_fraction)) as usize,
        limit: config.max_work,
    };
    let prepared = ContextData::build(instance, lifted, state, &mut budget);
    stats.setup_work = budget.work;
    stats.setup_seconds = start.elapsed().as_secs_f64();
    let mut ctx = match prepared {
        Ok(ctx) => ctx,
        Err(error) => {
            if let Some(stop) = error.downcast_ref::<Stop>() {
                stats.termination = if stop.0 == "time_limit" { "setup_time_limit" } else { "setup_work_limit" };
                stats.work = budget.work; stats.elapsed_seconds = start.elapsed().as_secs_f64();
                return Ok(stats);
            }
            return Err(error);
        }
    };
    stats.initial_violated_rows = Some(ctx.violated.len());
    stats.initial_normalized_violation = Some(ctx.total);
    let search_start = Instant::now();
    match run_search(state, lifted, &mut ctx, config, seed, &mut budget, &mut stats) {
        Ok(reason) => stats.termination = reason,
        Err(error) => {
            if let Some(stop) = error.downcast_ref::<Stop>() { stats.termination = stop.0; }
            else { return Err(error); }
        }
    }
    stats.search_seconds = search_start.elapsed().as_secs_f64();
    stats.final_violated_rows = Some(ctx.violated.len());
    stats.final_normalized_violation = Some(ctx.total);
    stats.final_objective = state.objective();
    // Only an apparently feasible candidate needs the expensive original-model
    // gate. This call is indivisible and may exceed the validation time reserve.
    if ctx.violated.is_empty() {
        let validation_start = Instant::now();
        match bnb::validate_incumbent(instance, state.assignment()) {
            Ok(objective) => {
                stats.final_objective = objective; stats.final_feasible = true;
                stats.termination = if stats.accepted_chains == 0 { "already_feasible" } else { "repaired" };
            }
            Err(error) => {
                stats.termination = "final_validation_failed";
                stats.validation_error = Some(error.to_string());
            }
        }
        stats.validation_seconds = validation_start.elapsed().as_secs_f64();
    }
    stats.work = budget.work;
    stats.elapsed_seconds = start.elapsed().as_secs_f64();
    Ok(stats)
}
