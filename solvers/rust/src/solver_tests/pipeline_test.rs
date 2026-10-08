//! Minimal coverage of the current pipeline's previously untested stages.
//! Fixtures are tiny; work/job/move limits avoid timing-sensitive assertions.
use crate::{constructive::{HeuristicState, dynamic::{self, DynamicConfig, SubsetReconstructor}},
    destroy_and_repair::{self, DestroyRepairConfig},
    ejection_chain_repair::{self, ChainRepairConfig}, lifted::LiftedModel,
    search_budget::{self, Deadline}, semantic_local_search::{self, LocalSearchConfig, LocalSearchTermination},
    semantic_repair::{self, RepairConfig, RepairTermination}, test_support::*};
use anyhow::Result;
use ommx::{Sense, v1::State};
use std::{collections::{BTreeSet, HashMap}, time::Instant};

// Exercise the actual dynamic path and its cheap-tail fallback on a fixture
// with one feasible schedule. Neither may lose the forced job or overload a row.
#[test]
fn dynamic_and_cheap_tail_produce_complete_consistent_schedules() -> Result<()> {
    let instance = chain_model();
    let structure = lift(&instance);
    let view = LiftedModel::build(&instance, &structure, None);
    for cap in [usize::MAX, 0] {
        let config = DynamicConfig { max_dynamic_jobs: cap, use_wall_clock: false, ..Default::default() };
        let first = dynamic::construct_with_time_limit(&instance, &view, config, 10.0)?;
        let repeat = dynamic::construct_with_time_limit(&instance, &view, config, 10.0)?;
        assert!(first.candidate.diagnostics.complete);
        feasible_objective(&instance, first.candidate.feasible_incumbent().unwrap())?;
        assert_cache(&instance, &view, &first.candidate.state)?;
        assert_eq!(first.candidate.state.assignment().entries, repeat.candidate.state.assignment().entries);
        if cap == 0 {
            assert_eq!(first.diagnostics.dynamic_stop, "job_limit");
            assert!(first.diagnostics.budget_completion_jobs > 0);
        } else {
            assert!(first.diagnostics.context_ready);
            assert!(first.diagnostics.candidates_scored > 0);
        }
    }
    Ok(())
}

// Preparation cutoffs return an error; an empty effective domain returns an
// explicitly incomplete candidate, which repair must not promote or work on.
#[test]
fn dynamic_cutoffs_and_empty_domains_never_claim_a_feasible_incumbent() -> Result<()> {
    let instance = chain_model();
    let structure = lift(&instance);
    let view = LiftedModel::build(&instance, &structure, None);
    assert!(dynamic::construct_with_time_limit(&instance, &view, DynamicConfig::default(), 0.0).is_err());
    assert!(dynamic::construct_with_time_limit(&instance, &view,
        DynamicConfig { max_work: 0, use_wall_clock: false, ..Default::default() }, 10.0).is_err());
    let impossible = schedule(&[(17, 1, 0), (105, 1, 1)],
        vec![row(1, true, &[(17, 1.0)], 0.0), row(2, true, &[(105, 1.0)], 0.0)],
        &[], Sense::Minimize);
    let structure = lift(&impossible);
    let view = LiftedModel::build(&impossible, &structure, None);
    let result = dynamic::construct_with_time_limit(&impossible, &view,
        DynamicConfig { use_wall_clock: false, ..Default::default() }, 10.0)?;
    assert!(!result.candidate.diagnostics.complete);
    assert!(result.candidate.feasible_incumbent().is_none());
    let repaired = semantic_repair::repair(&impossible, &view, result.candidate, RepairConfig::default())?;
    assert_eq!(repaired.diagnostics.termination, RepairTermination::IncompleteConstruction);
    assert_eq!(repaired.diagnostics.moves_applied, 0);
    assert!(repaired.feasible_incumbent().is_none());
    Ok(())
}

// LNS must run the same dynamic constructor against the current fixed exterior.
// Reusing immutable preparation with another exterior must not reuse stale loads.
#[test]
fn subset_reconstruction_respects_each_exterior_and_discards_cutoff_trials() -> Result<()> {
    let instance = swap_model(Sense::Minimize, false);
    let structure = lift(&instance);
    let view = LiftedModel::build(&instance, &structure, None);
    let builder = SubsetReconstructor::new(&instance, &view, Deadline::unlimited())?;
    let released = BTreeSet::from([1]);
    for ones in [[17, 204], [105, 203]] {
        let input = assignment(&instance, &ones);
        let state = HeuristicState::from_feasible_assignment(&instance, &view, &input)?;
        let result = builder.reconstruct_with_time_limit(&view, &state, &released,
            DynamicConfig { use_wall_clock: false, ..Default::default() }, 10.0)?;
        let trial = result.state.unwrap();
        assert_eq!(trial.assignment().entries, input.entries); // Only possible choice for A.
        assert_cache(&instance, &view, &trial)?;
        feasible_objective(&instance, trial.assignment())?;
        let stopped = builder.reconstruct_with_time_limit(&view, &state, &released,
            DynamicConfig::default(), 0.0)?;
        assert!(stopped.state.is_none());
        assert_eq!(state.assignment().entries, input.entries);
    }
    Ok(())
}

// Greedy cannot cross this plateau: A's move transfers the violation to B.
// Chains must evaluate B in the hypothetical state and commit the complete pair.
#[test]
fn ejection_chain_repairs_a_plateau_that_greedy_cannot_cross() -> Result<()> {
    let instance = chain_model();
    let structure = lift(&instance);
    let view = LiftedModel::build(&instance, &structure, None);
    let input = seeded(&instance, &view, &[(1, 0), (2, 1), (3, 0)])?;
    let greedy = semantic_repair::repair(&instance, &view, input, RepairConfig::default())?;
    assert_eq!(greedy.diagnostics.moves_applied, 0);
    assert!(!greedy.diagnostics.final_feasible);
    let mut state = greedy.state;
    let report = ejection_chain_repair::repair_with_time_limit(&instance, &view, &mut state,
        ChainRepairConfig { initial_chain_jobs: 2, max_chain_jobs: 2, ..Default::default() }, 10.0, 23)?;
    assert!(report.final_feasible);
    assert!(report.accepted_multi_job_chains > 0);
    feasible_objective(&instance, state.assignment())?;
    assert_cache(&instance, &view, &state)?;
    Ok(())
}

// Budget exhaustion during chain setup cannot partially mutate the caller's
// complete state or advertise unvalidated feasibility.
#[test]
fn ejection_chain_setup_cutoffs_leave_the_state_unchanged() -> Result<()> {
    let instance = chain_model();
    let structure = lift(&instance);
    let view = LiftedModel::build(&instance, &structure, None);
    for (seconds, work) in [(0.0, 100_000_000), (10.0, 0)] {
        let mut state = seeded(&instance, &view, &[(1, 0), (2, 1), (3, 0)])?.state;
        let before = state.assignment().entries.clone();
        let report = ejection_chain_repair::repair_with_time_limit(&instance, &view, &mut state,
            ChainRepairConfig { max_work: work, ..Default::default() }, seconds, 23)?;
        assert_eq!(report.accepted_chains, 0);
        assert!(!report.final_feasible);
        assert_eq!(state.assignment().entries, before);
        assert_cache(&instance, &view, &state)?;
    }
    Ok(())
}

// Single-job improvement obeys objective sense. Zero budget retains a feasible
// input, while an incomplete input is never returned as an incumbent.
#[test]
fn local_search_single_moves_and_input_gates() -> Result<()> {
    for sense in [Sense::Minimize, Sense::Maximize] {
        let cost = if sense == Sense::Minimize { 5.0 } else { -5.0 };
        let instance = schedule(&[(17, 1, 0), (105, 1, 1)], vec![], &[(17, cost)], sense);
        let structure = lift(&instance);
        let view = LiftedModel::build(&instance, &structure, None);
        let input = assignment(&instance, &[17]);
        let result = semantic_local_search::improve(&instance, &view, &input, LocalSearchConfig::default())?;
        assert_eq!(result.diagnostics.accepted_single_moves, 1);
        assert_eq!(feasible_objective(&instance, result.incumbent.as_ref().unwrap())?, 7.0);
        let stopped = semantic_local_search::improve_with_time_limit(&instance, &view, &input,
            LocalSearchConfig::default(), 0.0)?;
        assert_eq!(stopped.incumbent.unwrap().entries, input.entries);
        let invalid = State::from(HashMap::from([(17, 1.0)]));
        let rejected = semantic_local_search::improve(&instance, &view, &invalid, LocalSearchConfig::default())?;
        assert_eq!(rejected.diagnostics.termination, LocalSearchTermination::InvalidOrInfeasibleInput);
        assert!(rejected.incumbent.is_none());
    }
    Ok(())
}

// A paired swap escapes a single-job local optimum, but every original generic
// row must still be respected. Test both minimization and maximization.
#[test]
fn local_search_swaps_escape_single_moves_without_ignoring_generic_rows() -> Result<()> {
    for sense in [Sense::Minimize, Sense::Maximize] {
        for blocked in [false, true] {
            let instance = swap_model(sense, blocked);
            let structure = lift(&instance);
            let view = LiftedModel::build(&instance, &structure, None);
            let input = assignment(&instance, &[17, 204]);
            let singles = semantic_local_search::improve(&instance, &view, &input,
                LocalSearchConfig { enable_two_job_moves: false, ..Default::default() })?;
            assert_eq!(singles.incumbent.unwrap().entries, input.entries);
            let result = semantic_local_search::improve(&instance, &view, &input, LocalSearchConfig::default())?;
            let output = result.incumbent.unwrap();
            let objective = feasible_objective(&instance, &output)?;
            if blocked {
                assert_eq!(output.entries, input.entries);
                assert_eq!(result.diagnostics.accepted_two_job_moves, 0);
            } else {
                assert_eq!(objective, 7.0);
                assert_eq!(result.diagnostics.accepted_two_job_moves, 1);
            }
        }
    }
    Ok(())
}

// Regression for the old pre-feasibility-only D&R: feasible input must actually
// enter a dynamic reconstruction trial and accept a strict objective improvement.
#[test]
fn destroy_repair_improves_feasible_inputs_using_dynamic_reconstruction() -> Result<()> {
    for sense in [Sense::Minimize, Sense::Maximize] {
        let cost = if sense == Sense::Minimize { 5.0 } else { -5.0 };
        let instance = schedule(&[(17, 1, 0), (105, 1, 1)], vec![], &[(17, cost)], sense);
        let structure = lift(&instance);
        let view = LiftedModel::build(&instance, &structure, None);
        let input = assignment(&instance, &[17]);
        let result = destroy_and_repair::improve_with_time_limit(&instance, &view, &input,
            DestroyRepairConfig { max_attempts: 1, initial_destroy_jobs: 1, max_destroy_jobs: 1,
                reconstruction_seconds: 5.0, repair_seconds: 0.0 }, 10.0, 23)?;
        assert_eq!(result.diagnostics.attempts, 1);
        assert_eq!(result.diagnostics.accepted_trials, 1);
        assert_eq!(result.diagnostics.trials[0]["dynamic"]["policy"], "dynamic_lifted");
        assert!(result.diagnostics.trials[0]["dynamic"]["candidates_scored"].as_u64().unwrap() > 0);
        assert_eq!(feasible_objective(&instance, &result.incumbent)?, 7.0);
        assert_eq!(result.diagnostics.final_objective, 7.0);
        assert_eq!(input.entries, assignment(&instance, &[17]).entries);
    }
    Ok(())
}

// A cutoff or unsuccessful trial must preserve the input. Infeasible input is
// rejected at the boundary, not used as an objective incumbent.
#[test]
fn destroy_repair_retains_the_incumbent_on_cutoffs_and_rejected_trials() -> Result<()> {
    let instance = swap_model(Sense::Minimize, true);
    let structure = lift(&instance);
    let view = LiftedModel::build(&instance, &structure, None);
    let input = assignment(&instance, &[17, 204]);
    for (seconds, attempts) in [(0.0, 1), (10.0, 0), (10.0, 1)] {
        let result = destroy_and_repair::improve_with_time_limit(&instance, &view, &input,
            DestroyRepairConfig { max_attempts: attempts, initial_destroy_jobs: 2, max_destroy_jobs: 2,
                reconstruction_seconds: 5.0, repair_seconds: 0.0 }, seconds, 23)?;
        assert_eq!(result.diagnostics.accepted_trials, 0);
        if seconds > 0.0 && attempts > 0 {
            assert_eq!(result.diagnostics.attempts, 1);
            assert_eq!(result.diagnostics.trials.len(), 1);
            assert!(result.diagnostics.error.is_none());
        }
        assert_eq!(result.incumbent.entries, input.entries);
        feasible_objective(&instance, &result.incumbent)?;
    }
    let bad = assignment(&instance, &[17, 203]);
    assert!(destroy_and_repair::improve_with_time_limit(&instance, &view, &bad,
        DestroyRepairConfig::default(), 10.0, 23).is_err());
    Ok(())
}

// Public solve must preserve generic rows and original IDs, including models
// without job metadata where the lifted heuristic cannot provide a feasible seed.
#[test]
fn solver_pipeline_enforces_the_original_model_with_and_without_job_metadata() -> Result<()> {
    for scheduled in [false, true] {
        let starts = [(17, 1, 0), (105, 1, 1)];
        let rows = vec![row(1, true, &[(17, 1.0), (105, 1.0)], 1.0),
            row(2, false, &[(17, -1.0)], -1.0)];
        let mut vars = variables(&starts);
        if !scheduled {
            for v in vars.values_mut() { v.metadata.name = None; v.metadata.subscripts.clear(); }
        }
        let instance = model(vars, rows, &[(17, 5.0)], Sense::Minimize);
        let state = crate::solve(&instance, 10.0, 23)?;
        assert_eq!(state.entries, assignment(&instance, &[17]).entries);
        assert_eq!(feasible_objective(&instance, &state)?, 12.0);
    }
    Ok(())
}

// Expiry is a typed cancellation, not an arbitrary algorithm/model error.
// Use an already-expired deadline; no sleeps or elapsed-time thresholds.
#[test]
fn deadline_expiry_is_typed_and_clamps_remaining_time() -> Result<()> {
    let deadline = Deadline::new(Instant::now(), 0.0);
    assert_eq!(deadline.remaining(), 0.0);
    assert!(search_budget::timed_out(&deadline.check().unwrap_err()));
    let mut work = 255;
    assert!(search_budget::timed_out(&deadline.poll(&mut work).unwrap_err()));
    assert!(!search_budget::timed_out(&anyhow::anyhow!("unrelated failure")));
    Deadline::unlimited().check()?;
    Ok(())
}
