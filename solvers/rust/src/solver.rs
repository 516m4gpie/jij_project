//! EDIT THIS FILE: implement your optimization algorithm in solve().
//! Loading, printing, validation and saving are provided outside this file.
use crate::classify::{self, ConstraintTag, Evidence};
use anyhow::{Context, Result, ensure};
use ommx::{Instance, Sense, v1::State};
use std::time::Instant;
// for using json! macro to create constraint classification reports
use serde_json::json;

/// Return your best assignment within time_limit seconds; seed controls randomness.
///
/// Model access (see the assignment page in Notion and the notebook for the original equations):
/// - instance.decision_variables(): (VariableID, variable) pairs.
///   variable.metadata.name/subscripts identify x[j,t]; variable.bound() gives bounds.
/// - instance.objective(): constant_term() and linear_terms() -> (VariableID, Coefficient).
///   instance.sense() indicates minimization or maximization.
/// - instance.constraints(): (ConstraintID, constraint) pairs; each constraint has
///   name, subscripts, equality and function. Its function uses the same accessors.
/// - Equality::EqualToZero means f(x) == 0; LessThanOrEqualToZero means f(x) <= 0.
///
/// Use id.into_inner() and coefficient.into_inner() to obtain u64 and f64 values.
pub fn solve(instance: &Instance, time_limit: f64, seed: u64) -> Result<State> {
    // The provided LP module is ready to use in your algorithm below.
    // #[allow(unused_imports)] // The all-zero dummy does not call the LP solver yet.
    // use crate::lp::{Bounds, LpRelaxation, LpStatus};

    // Initialize a complete assignment. IDs are identifiers, NOT array positions.
    // let mut values = HashMap::new();
    // for id in instance.decision_variables().keys() {
    //    values.insert(id.into_inner(), 0.0);
    //}

    // ===== YOUR ALGORITHM STARTS HERE =====
    let start = Instant::now();
    ensure!(
        time_limit.is_finite() && time_limit >= 0.0,
        "time limit must be nonneg"
    );
    // LP call examples (uncomment/adapt inside your algorithm):
    // Bounds maps original OMMX variable IDs to (lower, upper).
    // Equal bounds fix a variable: (0.0, 0.0) fixes 0; (1.0, 1.0) fixes 1.
    // let mut lp = LpRelaxation::new(instance)?;     // Build ONCE, outside your node loop.
    // let parent_bounds = Bounds::new();           // Root; later use the stored node bounds.
    // let parent = lp.solve(&parent_bounds, remaining_seconds)?;
    // After an optimal LP, choose a fractional binary variable's ID from parent.values.
    // let mut left_bounds = parent_bounds.clone(); // Keep ALL ancestor restrictions.
    // left_bounds.insert(variable_id, (0.0, 0.0));  // New restriction: x[variable_id] = 0.
    // let left = lp.solve(&left_bounds, remaining_seconds)?;
    // let mut right_bounds = parent_bounds.clone(); // Copy the PARENT, not the left child.
    // right_bounds.insert(variable_id, (1.0, 1.0)); // New restriction: x[variable_id] = 1.
    // let right = lp.solve(&right_bounds, remaining_seconds)?;
    // Each call resets unspecified variables to their ORIGINAL bounds; branches do not leak.
    // To fix several variables, insert each ID and its (value, value) pair in the same map.
    // Recompute remaining_seconds from your overall time budget BEFORE EACH LP call.
    // Only LpStatus::Optimal has Some(objective) and values keyed by original IDs.
    // Other statuses: Infeasible, Unbounded, UnboundedOrInfeasible, Limit.
    //
    // Implement node selection, branching, incumbent updates and valid pruning here.
    // Track your time budget; a time-limited LP cannot justify discarding a node.
    // Use HiGHS for LP relaxations, not for its built-in MIP search.
    // Store your best INTEGER assignment in values, including every original ID.
    //
    // Mapping a schedule start[j] back to x[j,t], once YOUR algorithm found start:
    // for (id, variable) in instance.decision_variables() {
    //     let j = variable.metadata.subscripts[0] as usize;
    //     let t = variable.metadata.subscripts[1];
    //     values.insert(id.into_inner(), if start[j] == t { 1.0 } else { 0.0 });
    // }
    //
    // Debugging: eprintln!("...") prints to the terminal.
    // Full evaluation is available via instance.evaluate(&state, ATol::default())
    // (import ommx::{Evaluate, ATol}); account for its full-model cost in a search loop.
    // TODO: replace the all-zero dummy with your algorithm; respect time_limit and seed.
    let structure = classify::classify(instance)?;
    eprintln!(
        "Classification: {}",
        json!({
            "rows": structure.rows.len(),
            "fixed_zero": structure.count(ConstraintTag::FixedZero),
            "exactly_one": structure.count(ConstraintTag::ExactlyOne),
            "at_most_one": structure.count(ConstraintTag::AtMostOne),
            "weighted_capacity": structure.count(ConstraintTag::WeightedCapacity),
            "generic": structure.count(ConstraintTag::Generic),
            "exactly_one_variables": structure.exactly_one_variable_count(),
            "exactly_one_groups_disjoint": structure.exactly_one_groups_disjoint,
            "families": structure.family_counts(),
            "job_start_variables": structure.job_starts.len(),
            "named_structure": structure.rows.iter().filter(|r| r.classification.evidence == Evidence::NamedStructure).count(),
            "structural_fallback": structure.rows.iter().filter(|r| r.classification.evidence == Evidence::StructuralFallback).count(),
            "unknown": structure.rows.iter().filter(|r| r.classification.evidence == Evidence::Unknown).count(),
            "metadata_rejections": structure.rows.iter().filter(|r| r.classification.metadata_rejection.is_some()).count(),
            "rejection_examples": structure.rows.iter().filter_map(|r| {
                r.classification.metadata_rejection.map(|reason| json!({
                    "constraint_id": r.constraint_id, "name": r.name, "reason": reason,
                }))
            }).take(3).collect::<Vec<_>>(),
            "elapsed_seconds": start.elapsed().as_secs_f64(),
        })
    );

    // heuristic representation summary needed to work with higher level objects like "job start times" instead of just a lot of binary vars
    let lifted = crate::lifted::LiftedModel::build(instance, &structure, None);
    eprintln!(
        "Lifted: {}",
        json!({
            "jobs": lifted.jobs().len(),
            "choice_groups": lifted.choice_groups().len(),
            "bounds_candidates": lifted.job_domains().values().map(|d| d.bounds_available.len()).sum::<usize>(),
            "effective_candidates": lifted.job_domains().values().map(|d| d.effective_available.len()).sum::<usize>(),
            "forced_jobs": lifted.job_domains().values().filter(|d| d.forced_candidate().is_some()).count(),
            "empty_job_domains": lifted.empty_job_domains().count(),
            "forbidden_starts": lifted.forbidden_starts().len(),
            "conflict_groups": lifted.conflict_groups().len(),
            "capacity_views": lifted.capacity_views().len(),
            "resource_slots": lifted.resource_slots().len(),
            "cumulative_resources": lifted.cumulative_resources().len(),
            "cumulative_checkpoints": lifted.cumulative_checkpoints().len(),
            "skipped_groups": lifted.skipped_groups().len(),
            "unlifted_variables": lifted.unlifted_variables().len(),
        })
    );

// Live-domain construction; keep failures diagnostic so unsupported
// heuristic cases do not disable the existing exact solver.
let construction_start = Instant::now();
let construction_remaining = (time_limit - start.elapsed().as_secs_f64()).max(0.0);
let construction_seconds = (construction_remaining * 0.10).min(5.0);
let constructed = match crate::constructive::dynamic::construct_with_time_limit(
    instance,
    &lifted,
    crate::constructive::dynamic::DynamicConfig::default(),
    construction_seconds,
) {
    Ok(result) => {
        eprintln!("DynamicConstruction: {}", result.diagnostics.to_json());
        let candidate = result.candidate;
        let mut diagnostics = candidate.diagnostics.to_json();
        diagnostics["elapsed_seconds"] = json!(construction_start.elapsed().as_secs_f64());
        eprintln!("Construction: {}", diagnostics);
        Some(candidate)
    }
    Err(error) => {
        eprintln!(
            "Construction: {}",
            json!({
                "status": "unavailable",
                "reason": error.to_string(),
                "elapsed_seconds": construction_start.elapsed().as_secs_f64()
            })
        );
        None
    }
};


    // Keep the pre-repair diagnostics above; the repair result has its own
    // objective/feasibility fields because the construction may have changed.
    let mut reopt_seed = None;
    let mut heuristic = match constructed {
        Some(candidate) if candidate.feasible_incumbent().is_some() => {
            eprintln!(
                "Repair: {}",
                json!({"termination": "already_feasible", "moves_applied": 0})
            );
            Some((candidate.state.into_assignment(), "construction"))
        }
        Some(candidate) if !candidate.diagnostics.complete => {
            // A total construction cutoff can leave jobs unassigned. Neither
            // semantic repair nor a centered complete-schedule neighborhood
            // should consume their budgets on this unfinished construction.
            eprintln!("Repair: {}", json!({
                "termination": "skipped_incomplete_construction",
                "jobs_assigned": candidate.diagnostics.jobs_assigned,
                "jobs_total": candidate.diagnostics.jobs_total
            }));
            None
        }
        Some(candidate) => {
            //we want to preserve candidate if repair fails, so we can do reopt on it
            let construction_state = candidate.state.clone();
            let repair_start = Instant::now();
            let remaining = (time_limit - start.elapsed().as_secs_f64()).max(0.0);
            let repair_seconds = (remaining * 0.05).min(1.0);
            match crate::semantic_repair::repair_with_time_limit(
                instance,
                &lifted,
                candidate,
                crate::semantic_repair::RepairConfig::default(),
                repair_seconds,
            ) {
                Ok(repaired) => {
                    let mut diagnostics = repaired.diagnostics.to_json();
                    diagnostics["elapsed_seconds"] = json!(repair_start.elapsed().as_secs_f64());
                    eprintln!("Repair: {}", diagnostics);
                    if repaired.feasible_incumbent().is_some() {
                        Some((repaired.state.into_assignment(), "semantic_repair"))
                    } else {
                        // This is deliberately infeasible. It is NOT a B&B incumbent.
                        // Restricted reoptimization uses it as the fixed exterior
                        // and the center of its bounded-change neighborhood.
                        reopt_seed = Some(repaired.state);
                        None
                    }
                }
                Err(error) => {
                    eprintln!(
                        "Repair: {}",
                        json!({"termination": "unavailable", "reason": error.to_string()})
                    );
                    // Fall back to the complete constructive assignment.
                    reopt_seed = Some(construction_state);
                    None
                }
            }
        }
        None => None,
    };
    // Escape the single-job repair basin before paying for an exact neighborhood.
    // Keep the semantic state on failure: each committed chain improves the
    // complete center, even when this stage does not reach global feasibility.
    if heuristic.is_none() {
        if let Some(center) = reopt_seed.as_mut() {
            let remaining = (time_limit - start.elapsed().as_secs_f64()).max(0.0);
            let chain_seconds = (remaining * 0.25).min(20.0);
            if chain_seconds > 0.0 {
                match crate::ejection_chain_repair::repair_with_time_limit(
                    instance, &lifted, center,
                    crate::ejection_chain_repair::ChainRepairConfig::default(),
                    chain_seconds, seed,
                ) {
                    Ok(diagnostics) => {
                        eprintln!("EjectionChainRepair: {}", diagnostics.to_json());
                        if diagnostics.final_feasible {
                            heuristic = Some((center.assignment().clone(), "ejection_chain_repair"));
                        }
                    }
                    Err(error) => eprintln!("EjectionChainRepair: {}", json!({
                        "termination": "unavailable", "reason": error.to_string()
                    })),
                }
            } else {
                eprintln!("EjectionChainRepair: {}", json!({"termination": "skipped_no_time"}));
            }
        }
    }
    // A successful chain can open new single-job improving moves.
    // Run one cheap greedy repair pass again before paying for exact reoptimization.
    if heuristic.is_none() {
        if let Some(center) = reopt_seed.as_mut() {
            let repair2_start = Instant::now();
            let remaining = (time_limit - start.elapsed().as_secs_f64()).max(0.0);
            let repair2_seconds = (remaining * 0.05).min(1.0);

            if repair2_seconds > 0.0 {
                match crate::semantic_repair::repair_state_with_time_limit(
                    instance,
                    &lifted,
                    center,
                    crate::semantic_repair::RepairConfig::default(),
                    repair2_seconds,
                ) {
                    Ok(diagnostics) => {
                        let mut report = diagnostics.to_json();
                        report["elapsed_seconds"] =
                            json!(repair2_start.elapsed().as_secs_f64());

                        eprintln!("RepairAfterChains: {}", report);

                        if diagnostics.final_feasible {
                            heuristic = Some((
                                center.assignment().clone(),
                                "semantic_repair_after_chains",
                            ));
                        }
                    }
                    Err(error) => {
                        eprintln!(
                            "RepairAfterChains: {}",
                            json!({
                                "termination": "unavailable",
                                "reason": error.to_string(),
                                "elapsed_seconds": repair2_start.elapsed().as_secs_f64()
                            })
                        );
                    }
                }
        } else {
            eprintln!(
                "RepairAfterChains: {}",
                json!({"termination": "skipped_no_time"})
            );
        }
    }
}

    if heuristic.is_none() {
        if let Some(center) = reopt_seed.as_ref() {
            let remaining = (time_limit - start.elapsed().as_secs_f64()).max(0.0);

            // Spend only part of the remaining budget here.
            // The unrestricted global B&B still gets the rest.
            let reopt_seconds = (remaining * 0.50).min(60.0);

            if reopt_seconds > 0.0 {
                let reopt_config = crate::restricted_reopt::RestrictedReoptConfig {
                    time_limit: reopt_seconds,
                    max_blocker_depth: 4,
                    max_escape_moves: 3,
                    max_attempts: 7,

                    initial_max_blocks: 8,
                    max_blocks: 512,

                    initial_max_free_variables: 256,
                    max_free_variables: 16_384,
                    max_blockers_per_row: 3,
                    planning_work_limit: 64_000_000,
                    max_witnesses_per_block: 2,
                    max_path_rows: 4096,
                    allow_full_release: false,

                    initial_max_changes: 2,
                    max_changes: 512,
                    max_radius_attempts: 10,
                    initial_attempt_seconds: 2.0,
                    max_attempt_seconds: 52.0,

                    ..crate::restricted_reopt::RestrictedReoptConfig::default()
                };
                match crate::restricted_reopt::reoptimize_assignment(
                    instance,
                    &lifted,
                    center.assignment(),
                    reopt_config,
                    seed,
                ) {
                    Ok(result) => {
                        eprintln!(
                            "RestrictedReopt: {}",
                            result.diagnostics.to_json()
                        );

                        if let Some(state) = result.incumbent {
                            heuristic = Some((state, "restricted_reopt"));
                        }
                    }

                    Err(error) => {
                        eprintln!(
                            "RestrictedReopt: {}",
                            json!({
                                "termination": "unavailable",
                                "reason": error.to_string()
                            })
                        );
                    }
                }
            }
        }
    }

    // Improve any feasible heuristic incumbent, regardless of its source.
    // Borrow the seed so errors/unsupported cases keep the validated original.
    if let Some((incumbent, source)) = heuristic.as_mut() {
        let remaining = (time_limit - start.elapsed().as_secs_f64()).max(0.0);
        let local_seconds = (remaining * 0.10).min(5.0);
        if local_seconds > 0.0 {
            match crate::semantic_local_search::improve_with_time_limit(
                instance,
                &lifted,
                incumbent,
                crate::semantic_local_search::LocalSearchConfig::default(),
                local_seconds,
            ) {
                Ok(result) => {
                    let improved = result.diagnostics.accepted_single_moves
                        + result.diagnostics.accepted_two_job_moves > 0;
                    let mut diagnostics = result.diagnostics.to_json();
                    diagnostics["input_source"] = json!(*source);
                    eprintln!("LocalSearch: {}", diagnostics);
                    if let Some(state) = result.incumbent {
                        *incumbent = state;
                        if improved { *source = "semantic_local_search"; }
                    }
                }
                Err(error) => eprintln!(
                    "LocalSearch: {}",
                    json!({"termination": "unavailable", "reason": error.to_string()})
                ),
            }
        } else {
            eprintln!("LocalSearch: {}", json!({"termination": "skipped_no_time"}));
        }
    } else {
        eprintln!("LocalSearch: {}", json!({"termination": "skipped_no_feasible_incumbent"}));
    }

    // time used for classification and support infrastructure is counted against the overall time
    let remaining = (time_limit - start.elapsed().as_secs_f64()).max(0.0);
    // Only original-model-validated feasible candidates become B&B incumbents.
    // None uses plain B&B; the search itself retains or improves any supplied seed.
    // This is a fresh unrestricted search: no local fixings, radius row, frontier,
    // or restricted bound survives the reoptimization stage.
    let initial_incumbent = heuristic.as_ref().map(|(state, _)| state);
    let report =
        crate::bnb::solve_with_report_and_incumbent(instance, remaining, seed, initial_incumbent)?;
    eprintln!("Search: {}", report.to_json());
    // This label describes provenance only; B&B is the sole result owner.
    let source = if report.stats.warm_start_accepted && report.stats.incumbent_updates == 1 {
        heuristic.as_ref().map_or("bnb", |(_, source)| *source)
    } else {
        "bnb"
    };
    let state = report.incumbent.context(format!(
        "No feasible solution found (termination: {})",
        report.termination.as_str()
    ))?;
    eprintln!(
        "Result: {}",
        json!({"source": source, "objective": report.objective, "feasible": true})
    );
    // ===== YOUR ALGORITHM ENDS HERE =====

    Ok(state) // The runner evaluates feasibility; do not set it yourself.
}
