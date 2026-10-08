//! Post-feasibility objective LNS: objective-directed destruction, the CURRENT
//! dynamic constructor on that subset, then greedy -> default chains -> greedy.
//! Only validated feasible objective improvements replace the incumbent.
use crate::{
    bnb::{self, FEASIBILITY_TOL},
    constructive::{HeuristicState, dynamic::{DynamicConfig, SubsetReconstructor}},
    ejection_chain_repair::{self, ChainRepairConfig},
    lifted::{LiftedModel, StartCandidate},
    search_budget::{self, Deadline},
    semantic_repair::{self, RepairConfig},
};
use anyhow::{Context, Result, ensure};
use ommx::{Equality, Instance, Sense, v1::State};
use serde_json::{Value, json};
use std::{cmp::Ordering, collections::{BTreeMap, BTreeSet}, time::Instant};

const OBJECTIVE_EPS: f64 = 1.0e-9;

#[derive(Debug, Clone, Copy)]
pub struct DestroyRepairConfig {
    pub max_attempts: usize,
    pub initial_destroy_jobs: usize,
    pub max_destroy_jobs: usize,
    pub reconstruction_seconds: f64,
    /// Shared by the existing greedy -> chains -> greedy sequence.
    pub repair_seconds: f64,
}
impl Default for DestroyRepairConfig {
    fn default() -> Self {
        Self { max_attempts: 6, initial_destroy_jobs: 20, max_destroy_jobs: 50,
            reconstruction_seconds: 2.0, repair_seconds: 3.0 }
    }
}

#[derive(Debug)]
pub struct DestroyRepairDiagnostics {
    pub termination: &'static str,
    pub attempts: usize,
    pub accepted_trials: usize,
    pub initial_objective: f64,
    pub final_objective: f64,
    pub elapsed_seconds: f64,
    pub trials: Vec<Value>,
    pub error: Option<String>,
}
impl DestroyRepairDiagnostics {
    pub fn to_json(&self) -> Value {
        json!({"policy": "feasible_objective_lns", "termination": self.termination,
            "attempts": self.attempts, "accepted_trials": self.accepted_trials,
            "initial_objective": self.initial_objective, "final_objective": self.final_objective,
            "elapsed_seconds": self.elapsed_seconds, "trials": self.trials, "error": self.error})
    }
}
pub struct DestroyRepairResult {
    /// Always the validated input or a validated, strictly better assignment.
    pub incumbent: State,
    pub diagnostics: DestroyRepairDiagnostics,
}

fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

/// Only tiny lists (at most 64 jobs or 3 alternatives); no whole-model sort.
fn offer<T>(items: &mut Vec<T>, item: T, cap: usize, compare: impl Fn(&T, &T) -> Ordering) {
    let at = items.iter().position(|old| compare(&item, old).is_lt()).unwrap_or(items.len());
    if at < cap {
        items.insert(at, item);
        if items.len() > cap { items.pop(); }
    }
}

struct Anchor { job: i64, priority: f64, tie: u64, alternatives: Vec<(f64, StartCandidate)> }
fn choose_jobs(best: &HeuristicState, lifted: &LiftedModel<'_>,
    builder: &SubsetReconstructor, sign: f64, count: usize, salt: u64,
    deadline: Deadline) -> Result<BTreeSet<i64>> {
    let mut work = 0;
    let mut ranked: Vec<Anchor> = Vec::new();
    for (&job, selected) in best.selected() {
        deadline.poll(&mut work)?;
        let from = (*selected).context("Incomplete LNS incumbent")?;
        let domain = lifted.job_domain(job).context("Missing LNS job domain")?;
        if domain.effective_available.len() < 2 { continue; }
        let current = sign * builder.cost(from.variable_id);
        let mut alternatives = Vec::new();
        for &candidate in &domain.effective_available {
            deadline.poll(&mut work)?;
            let cost = sign * builder.cost(candidate.variable_id);
            if cost < current - OBJECTIVE_EPS {
                offer(&mut alternatives, (cost, candidate), 3, |a, b|
                    a.0.total_cmp(&b.0).then_with(|| a.1.variable_id.cmp(&b.1.variable_id)));
            }
        }
        if alternatives.is_empty() { continue; }
        let gain = current - alternatives[0].0;
        ensure!(gain.is_finite(), "Non-finite LNS assignment regret");
        let tie = mix(salt ^ job as u64);
        // Seeded weights in [0.5, 1] vary the neighborhood while favoring high
        // objective regret. This changes destruction only, never dynamic scores.
        let weight = 0.5 + 0.5 * ((tie >> 11) as f64 / ((1_u64 << 53) as f64));
        offer(&mut ranked, Anchor { job, priority: gain * weight, tie, alternatives }, count, |a, b|
            b.priority.total_cmp(&a.priority).then_with(|| a.tie.cmp(&b.tie)));
    }
    let roots = ranked.len().min(8).min(count);
    let mut released: BTreeSet<_> = ranked.iter().take(roots).map(|j| j.job).collect();
    let mut seen_rows = BTreeSet::new();
    let mut blockers = BTreeMap::<i64, f64>::new();
    'neighbors: for anchor in ranked.iter().take(roots) {
        let from = best.selected()[&anchor.job].unwrap();
        let old = lifted.candidate_effects(from.variable_id).context("Missing anchor effects")?;
        for &(_, to) in &anchor.alternatives {
            let new = lifted.candidate_effects(to.variable_id).context("Missing alternative effects")?;
            for effect in old.row_effects.iter().chain(new.row_effects.iter()) {
                deadline.poll(&mut work)?;
                if seen_rows.len() >= 64 { break 'neighbors; }
                let r = effect.row_index;
                let row = &lifted.structure().rows[r];
                let after = best.row_activities()[r] - old.effect_on_row(r).unwrap_or(0.0)
                    + new.effect_on_row(r).unwrap_or(0.0);
                let violation = |activity: f64| if row.equality == Equality::EqualToZero {
                    (activity - row.rhs).abs()
                } else { (activity - row.rhs).max(0.0) };
                let debt = violation(after);
                if debt <= FEASIBILITY_TOL || !seen_rows.insert(r) { continue; }
                for &(id, coefficient) in &row.terms {
                    deadline.poll(&mut work)?;
                    let Some(meta) = lifted.structure().job_starts.get(&id) else { continue; };
                    if released.contains(&meta.job) || best.assignment().entries.get(&id).copied() != Some(1.0)
                        || !lifted.job_domain(meta.job).is_some_and(|d| d.effective_available.len() > 1) { continue; }
                    let relief = (debt - violation(after - coefficient)).max(0.0);
                    if relief > 0.0 {
                        let score = blockers.entry(meta.job).or_default();
                        *score += anchor.priority * (relief / debt.max(coefficient.abs()).max(1.0));
                        ensure!(score.is_finite(), "Non-finite LNS blocker score");
                    }
                }
            }
        }
    }
    let mut neighbors = Vec::new();
    for (job, score) in blockers {
        deadline.poll(&mut work)?;
        offer(&mut neighbors, (job, score, mix(salt ^ job as u64)), count - released.len(), |a, b|
            b.1.total_cmp(&a.1).then_with(|| a.2.cmp(&b.2)));
    }
    released.extend(neighbors.into_iter().map(|j| j.0));
    for anchor in ranked {
        if released.len() >= count { break; }
        released.insert(anchor.job);
    }
    deadline.check()?;
    Ok(released)
}

/// The same repair policies/configurations as the feasible-seed pipeline.
/// Only time slices are smaller; no bespoke chain-depth or move-count limits.
fn repair_trial(instance: &Instance, lifted: &LiftedModel<'_>, trial: &mut HeuristicState,
    parent: Deadline, seconds: f64, seed: u64) -> Result<Vec<Value>> {
    let deadline = Deadline::new(Instant::now(), seconds.min(parent.remaining()));
    let remaining = || deadline.remaining().min(parent.remaining());
    let mut reports = Vec::new();
    let mut work = 0;
    let mut needs_repair = false;
    for r in 0..trial.row_activities().len() {
        parent.poll(&mut work)?;
        needs_repair |= trial.row_violation(lifted.structure(), r) > FEASIBILITY_TOL;
    }
    if needs_repair && remaining() > 0.0 {
        let report = semantic_repair::repair_state_with_time_limit(instance, lifted, trial,
            RepairConfig::default(), remaining() * 0.20)?;
        needs_repair = !report.final_feasible;
        reports.push(json!({"phase": "greedy", "termination": report.termination.as_str(),
            "moves": report.moves_applied, "feasible": report.final_feasible}));
    }
    if needs_repair && remaining() > 0.0 {
        let report = ejection_chain_repair::repair_with_time_limit(instance, lifted, trial,
            ChainRepairConfig::default(), remaining() * 0.80, seed)?;
        needs_repair = !report.final_feasible;
        reports.push(json!({"phase": "chains", "termination": report.termination,
            "accepted_chains": report.accepted_chains, "feasible": report.final_feasible}));
    }
    if needs_repair && remaining() > 0.0 {
        let report = semantic_repair::repair_state_with_time_limit(instance, lifted, trial,
            RepairConfig::default(), remaining())?;
        reports.push(json!({"phase": "greedy_after_chains", "termination": report.termination.as_str(),
            "moves": report.moves_applied, "feasible": report.final_feasible}));
    }
    Ok(reports)
}

/// Feasible input only. Errors/cutoffs inside the loop preserve all previously
/// validated improvements. Reconstruction and repair are private. All returned
/// objectives come from original-model validation, not sparse activity scores.
pub fn improve_with_time_limit(instance: &Instance, lifted: &LiftedModel<'_>,
    incumbent: &State, config: DestroyRepairConfig, time_limit: f64, seed: u64,
) -> Result<DestroyRepairResult> {
    let start = Instant::now();
    ensure!(time_limit.is_finite() && time_limit >= 0.0, "Invalid objective LNS time limit");
    ensure!((1..=64).contains(&config.max_destroy_jobs)
        && (1..=config.max_destroy_jobs).contains(&config.initial_destroy_jobs)
        && config.reconstruction_seconds.is_finite() && config.reconstruction_seconds >= 0.0
        && config.repair_seconds.is_finite() && config.repair_seconds >= 0.0, "Invalid objective LNS limits");
    let mut best = HeuristicState::from_feasible_assignment(instance, lifted, incumbent)?;
    let mut objective = best.objective(); // from_feasible_assignment already validated it.
    let sign = if instance.sense() == Sense::Minimize { 1.0 } else { -1.0 };
    let mut diagnostics = DestroyRepairDiagnostics { termination: "attempt_limit", attempts: 0,
        accepted_trials: 0, initial_objective: objective, final_objective: objective,
        elapsed_seconds: 0.0, trials: Vec::new(), error: None };
    // Final validation is indivisible. Keep a small phase reserve and accept a
    // completed feasible improvement even if a repair call overran its slice.
    let deadline = Deadline::new(start, time_limit * 0.90);
    let outcome = (|| -> Result<&'static str> {
        let builder = SubsetReconstructor::new(instance, lifted, deadline)?;
        let mut size = config.initial_destroy_jobs;
        for attempt in 0..config.max_attempts {
            deadline.check()?;
            let salt = mix(seed.wrapping_add(attempt as u64));
            let released = choose_jobs(&best, lifted, &builder, sign, size, salt, deadline)?;
            if released.is_empty() { return Ok("no_objective_anchors"); }
            diagnostics.attempts += 1;
            let result = builder.reconstruct_with_time_limit(lifted, &best, &released,
                DynamicConfig::default(), config.reconstruction_seconds.min(deadline.remaining()))?;
            let mut log = json!({"destroyed_jobs": released.len(), "dynamic": result.diagnostics.to_json(),
                "accepted": false});
            let Some(mut trial) = result.state else {
                log["outcome"] = json!("incomplete_reconstruction");
                diagnostics.trials.push(log);
                size = size.saturating_add(10).min(config.max_destroy_jobs);
                continue;
            };
            if deadline.remaining() > 0.0 {
                match repair_trial(instance, lifted, &mut trial, deadline, config.repair_seconds, salt) {
                    Ok(reports) => log["repair"] = json!(reports),
                    Err(error) if search_budget::timed_out(&error) => {
                        log["repair_stop"] = json!("time_limit");
                    }
                    Err(error) => return Err(error),
                }
            }
            // Original-model feasibility and objective are the ONLY commit gate.
            // Infeasible trials, equal objectives and worse objectives are dropped.
            match bnb::validate_incumbent(instance, trial.assignment()) {
                Ok(value) => {
                    log["feasible"] = json!(true);
                    log["objective"] = json!(value);
                    if sign * (value - objective) < -OBJECTIVE_EPS {
                        best = trial;
                        objective = value;
                        diagnostics.accepted_trials += 1;
                        log["accepted"] = json!(true);
                        size = config.initial_destroy_jobs;
                    } else { size = size.saturating_add(10).min(config.max_destroy_jobs); }
                }
                Err(_) => {
                    log["feasible"] = json!(false);
                    size = size.saturating_add(10).min(config.max_destroy_jobs);
                }
            }
            diagnostics.trials.push(log);
        }
        Ok("attempt_limit")
    })();
    match outcome {
        Ok(reason) => diagnostics.termination = reason,
        Err(error) if search_budget::timed_out(&error) => diagnostics.termination = "time_limit",
        Err(error) => {
            diagnostics.termination = "unavailable";
            diagnostics.error = Some(error.to_string());
        }
    }
    diagnostics.final_objective = objective;
    diagnostics.elapsed_seconds = start.elapsed().as_secs_f64();
    Ok(DestroyRepairResult { incumbent: best.into_assignment(), diagnostics })
}
