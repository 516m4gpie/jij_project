//! Neighborhood policy tests use an injected search; end-to-end tests use tiny
//! LPs only when run by the user. No timing assertion depends on solving fast.
use super::*;
use crate::classify::classify;
use std::collections::HashMap;
use ommx::{Bound, Constraint, DecisionVariable, Function, Sense, VariableID, coeff, linear};

fn row(id: u64, equal: bool, terms: &[(u64, f64)], rhs: f64) -> Constraint {
    let mut f = Function::Zero;
    if rhs != 0.0 { f += Function::from(coeff!(-rhs)); }
    for &(id, a) in terms { if a != 0.0 { f += Function::from(coeff!(a) * linear!(id)); } }
    if equal { Constraint::equal_to_zero(id.into(), f) }
    else { Constraint::less_than_or_equal_to_zero(id.into(), f) }
}
fn owner(id: u64, job: i64, ids: &[u64]) -> Constraint {
    let mut r = row(id, true, &ids.iter().map(|&v| (v, 1.0)).collect::<Vec<_>>(), 1.0);
    r.name = Some("one_start_per_order".into()); r.subscripts = vec![job]; r
}
fn model(
    starts: &[(u64, i64, i64)], extras: &[u64], rows: Vec<Constraint>,
    bounds: &[(u64, f64, f64)], sense: Sense,
) -> Instance {
    let mut vars: BTreeMap<VariableID, DecisionVariable> = starts.iter().map(|&(id, j, t)| {
        let mut v = DecisionVariable::binary(id.into());
        v.metadata.name = Some("x".into()); v.metadata.subscripts = vec![j, t]; (id.into(), v)
    }).chain(extras.iter().map(|&id| (id.into(), DecisionVariable::binary(id.into())))).collect();
    for &(id, lo, hi) in bounds {
        let variable_id = VariableID::from(id);
        let v = vars.remove(&variable_id).unwrap();
        vars.insert(variable_id, v.with_bound(Bound::new(lo, hi).unwrap(), ATol::default()).unwrap());
    }
    let mut objective = Function::from(coeff!(7.0));
    for id in vars.keys() { let id = id.into_inner(); objective += Function::from(coeff!(1.0) * linear!(id)); }
    Instance::new(sense, objective, vars, rows.into_iter().map(|r| (r.id, r)).collect()).unwrap()
}
fn state(entries: &[(u64, f64)]) -> State { State::from(entries.iter().copied().collect::<HashMap<_, _>>()) }
fn config() -> RestrictedReoptConfig {
    RestrictedReoptConfig {
        time_limit: 60.0, max_attempts: 3, initial_max_blocks: 1, max_blocks: 4,
        initial_max_free_variables: 2, max_free_variables: 8,
        initial_attempt_seconds: 5.0, max_attempt_seconds: 10.0,
        diversify_ties: false, allow_full_release: false, ..Default::default()
    }
}
fn chain(sense: Sense) -> (Instance, State) {
    // A must move; moving A requires B, and moving B requires C. No release of
    // only one or two jobs is feasible. Fourth job is an unrelated frozen exterior.
    let instance = model(&[(17,1,0),(105,1,1),(203,2,0),(204,2,1),
        (901,3,0),(999,3,1),(1001,4,0),(1009,4,1)], &[], vec![
        owner(10,1,&[17,105]), owner(20,2,&[203,204]),
        owner(30,3,&[901,999]), owner(40,4,&[1001,1009]),
        row(50,false,&[(105,-1.0)],-0.5),
        row(60,false,&[(105,1.0),(204,-1.0)],0.0),
        row(70,false,&[(204,1.0),(999,-1.0)],0.0),
    ], &[], sense);
    (instance, state(&[(17,1.0),(105,0.0),(203,1.0),(204,0.0),
        (901,1.0),(999,0.0),(1001,1.0),(1009,0.0)]))
}
fn mock_report(instance: &Instance, fixes: &Bounds, termination: Termination) -> Result<SearchReport> {
    let mut report = bnb::find_feasible_with_options_and_fixings(instance,
        Options { time_limit: 0.0, node_limit: Some(0), seed: 23 }, fixes)?;
    report.termination = termination; Ok(report)
}

#[test]
fn expands_two_hops_to_repair_a_three_job_chain_in_both_senses() -> Result<()> {
    for sense in [Sense::Minimize, Sense::Maximize] {
        let (instance, seed) = chain(sense);
        let original = seed.entries.clone();
        let structure = classify(&instance)?;
        let lifted = LiftedModel::build(&instance, &structure, None);
        let result = reoptimize_assignment(&instance, &lifted, &seed, config(), 23)?;
        assert_eq!(result.diagnostics.termination, RestrictedReoptTermination::Feasible);
        assert_eq!(result.diagnostics.attempts.len(), 3);
        assert_eq!(result.diagnostics.attempts[0].termination, "infeasible");
        assert_eq!(result.diagnostics.attempts[1].termination, "infeasible");
        let final_state = result.incumbent.unwrap();
        for id in [105,204,999,1001] { assert_eq!(final_state.entries[&id], 1.0); }
        assert_eq!(final_state.entries[&1009], 0.0);
        assert!(instance.evaluate(&final_state, ATol::new(FEASIBILITY_TOL)?)?.feasible());
        assert_eq!(seed.entries, original);
        assert!(!result.diagnostics.attempts[2].full_release);
    }
    Ok(())
}

#[test]
fn unselected_negative_contributor_can_be_the_entire_repair_core() -> Result<()> {
    let instance = model(&[(17,1,0),(203,2,0),(204,2,1)], &[], vec![
        owner(10,1,&[17]), owner(20,2,&[203,204]),
        row(50,false,&[(17,1.0),(204,-2.0)],0.0)], &[], Sense::Minimize);
    let seed = state(&[(17,1.0),(203,1.0),(204,0.0)]);
    let structure = classify(&instance)?; let lifted = LiftedModel::build(&instance,&structure,None);
    let result = reoptimize_assignment(&instance,&lifted,&seed,config(),23)?;
    assert_eq!(result.diagnostics.attempts[0].blocks, vec![DecisionBlock::Job(2)]);
    assert_eq!(result.incumbent.unwrap().entries[&204], 1.0);
    Ok(())
}

#[test]
fn equality_deficit_selects_a_job_that_can_increase_activity() -> Result<()> {
    let instance = model(&[(17,1,0),(203,2,0),(204,2,1)], &[], vec![
        owner(10,1,&[17]), owner(20,2,&[203,204]),
        row(50,true,&[(17,1.0),(204,1.0)],2.0)], &[], Sense::Minimize);
    let seed = state(&[(17,1.0),(203,1.0),(204,0.0)]);
    let structure = classify(&instance)?; let lifted = LiftedModel::build(&instance,&structure,None);
    let result = reoptimize_assignment(&instance,&lifted,&seed,config(),23)?;
    assert_eq!(result.incumbent.unwrap().entries[&204],1.0);
    Ok(())
}

#[test]
fn unowned_binary_blocker_is_released_instead_of_frozen_forever() -> Result<()> {
    let instance = model(&[(17,1,0)], &[901], vec![owner(10,1,&[17]),
        row(50,false,&[(17,1.0),(901,-2.0)],0.0)], &[], Sense::Minimize);
    let seed = state(&[(17,1.0),(901,0.0)]);
    let structure = classify(&instance)?; let lifted = LiftedModel::build(&instance,&structure,None);
    let result = reoptimize_assignment(&instance,&lifted,&seed,config(),23)?;
    assert_eq!(result.diagnostics.attempts[0].blocks,vec![DecisionBlock::Binary(901)]);
    assert_eq!(result.incumbent.unwrap().entries[&901],1.0);
    Ok(())
}

#[test]
fn anonymous_exactly_one_group_is_repaired_as_a_whole_block() -> Result<()> {
    let instance = model(&[], &[17,105], vec![row(10,true,&[(17,1.0),(105,1.0)],1.0)], &[], Sense::Minimize);
    let seed = state(&[(17,0.0),(105,0.0)]);
    let structure = classify(&instance)?; let lifted = LiftedModel::build(&instance,&structure,None);
    assert!(lifted.jobs().is_empty()); assert_eq!(lifted.choice_groups().len(),1);
    let result = reoptimize_assignment(&instance,&lifted,&seed,config(),23)?;
    assert!(matches!(result.diagnostics.attempts[0].blocks[0],DecisionBlock::Choice(_)));
    assert_eq!(result.diagnostics.attempts[0].free_variables,2);
    assert!(result.incumbent.is_some());
    Ok(())
}

#[test]
fn neighborhood_keeps_forbidden_and_original_bound_excluded_options_fixed() -> Result<()> {
    let instance = model(&[(17,1,0),(105,1,1),(203,1,2),(204,1,3)], &[], vec![
        owner(10,1,&[17,105,203,204]), row(20,false,&[(203,1.0)],0.0),
        row(30,false,&[(204,-1.0)],-0.5)], &[(17,0.0,0.0)], Sense::Minimize);
    let seed = state(&[(17,0.0),(105,1.0),(203,0.0),(204,0.0)]);
    let structure = classify(&instance)?; let lifted = LiftedModel::build(&instance,&structure,None);
    let result = reoptimize_with_search(&instance,&lifted,&seed,
        RestrictedReoptConfig {max_attempts:1,..config()},23,|_,fixes| {
            assert_eq!(fixes.get(&17),Some(&(0.0,0.0)));
            assert_eq!(fixes.get(&203),Some(&(0.0,0.0)));
            assert!(!fixes.contains_key(&105)); assert!(!fixes.contains_key(&204));
            mock_report(&instance,fixes,Termination::NodeLimit)
        })?;
    assert!(result.incumbent.is_none());
    Ok(())
}

#[test]
fn variable_cap_never_splits_a_job_and_grows_before_searching() -> Result<()> {
    let instance = model(&[(17,1,0),(105,1,1),(203,1,2)], &[], vec![
        owner(10,1,&[17,105,203]),row(20,false,&[(105,-1.0)],-0.5)], &[], Sense::Minimize);
    let seed = state(&[(17,1.0),(105,0.0),(203,0.0)]);
    let structure = classify(&instance)?; let lifted = LiftedModel::build(&instance,&structure,None);
    let cfg = RestrictedReoptConfig {max_attempts:2,initial_max_free_variables:2,max_free_variables:4,..config()};
    let mut calls = 0;
    let result = reoptimize_with_search(&instance,&lifted,&seed,cfg,23,|_,fixes| {
        calls += 1; assert!(fixes.is_empty()); mock_report(&instance,fixes,Termination::NodeLimit)
    })?;
    assert_eq!(calls,1);
    assert_eq!(result.diagnostics.attempts[0].termination,"insufficient_row_coverage");
    assert_eq!(result.diagnostics.attempts[0].free_variables,0);
    assert_eq!(result.diagnostics.attempts[1].free_variables,3);
    Ok(())
}

#[test]
fn all_disconnected_violations_must_be_covered_before_any_lp_search() -> Result<()> {
    let instance = model(&[(17,1,0),(105,1,1),(203,2,0),(204,2,1)], &[], vec![
        owner(10,1,&[17,105]),owner(20,2,&[203,204]),
        row(30,false,&[(105,-1.0)],-0.5),row(40,false,&[(204,-1.0)],-0.5)], &[], Sense::Minimize);
    let seed = state(&[(17,1.0),(105,0.0),(203,1.0),(204,0.0)]);
    let structure=classify(&instance)?; let lifted=LiftedModel::build(&instance,&structure,None);
    let mut calls=0;
    let result=reoptimize_with_search(&instance,&lifted,&seed,
        RestrictedReoptConfig {max_attempts:2,..config()},23,|_,fixes| {
            calls+=1; assert!(fixes.is_empty()); mock_report(&instance,fixes,Termination::NodeLimit)
        })?;
    assert_eq!(calls,1);
    assert_eq!(result.diagnostics.attempts[0].uncovered_constraint_ids.len(),1);
    assert_eq!(result.diagnostics.attempts[1].core_blocks,2);
    Ok(())
}

#[test]
fn already_feasible_seed_survives_zero_budget_without_backend_calls() -> Result<()> {
    let (instance, mut seed)=chain(Sense::Minimize);
    for id in [17,203,901] {seed.entries.insert(id,0.0);}
    for id in [105,204,999] {seed.entries.insert(id,1.0);}
    let structure=classify(&instance)?; let lifted=LiftedModel::build(&instance,&structure,None);
    let result=reoptimize_with_search(&instance,&lifted,&seed,
        RestrictedReoptConfig {time_limit:0.0,max_attempts:0,..config()},23,
        |_,_| panic!("Feasible seed needs no search"))?;
    assert_eq!(result.diagnostics.termination,RestrictedReoptTermination::AlreadyFeasible);
    assert_eq!(result.incumbent.unwrap().entries,seed.entries);
    Ok(())
}

#[test]
fn zero_budget_or_attempt_limit_returns_no_false_incumbent() -> Result<()> {
    let (instance,seed)=chain(Sense::Minimize);
    let structure=classify(&instance)?; let lifted=LiftedModel::build(&instance,&structure,None);
    for cfg in [RestrictedReoptConfig {time_limit:0.0,..config()},
        RestrictedReoptConfig {max_attempts:0,..config()}] {
        let result=reoptimize_with_search(&instance,&lifted,&seed,cfg,23,
            |_,_| panic!("Disabled search must not call LP"))?;
        assert!(result.incumbent.is_none()); assert!(result.diagnostics.attempts.is_empty());
    }
    Ok(())
}

#[test]
fn malformed_assignments_and_configuration_are_rejected() -> Result<()> {
    let (instance,seed)=chain(Sense::Minimize);
    let structure=classify(&instance)?; let lifted=LiftedModel::build(&instance,&structure,None);
    let mut missing=seed.clone(); missing.entries.remove(&17);
    let mut extra=seed.clone(); extra.entries.insert(99999,0.0);
    let mut fractional=seed.clone(); fractional.entries.insert(17,0.5);
    let mut nonfinite=seed.clone(); nonfinite.entries.insert(17,f64::NAN);
    for bad in [missing,extra,fractional,nonfinite] {
        assert!(reoptimize_with_search(&instance,&lifted,&bad,config(),23,|_,_| panic!()).is_err());
    }
    for cfg in [RestrictedReoptConfig {time_limit:f64::NAN,..config()},
        RestrictedReoptConfig {initial_max_blocks:0,..config()},
        RestrictedReoptConfig {initial_node_limit:0,..config()},
        RestrictedReoptConfig {initial_attempt_seconds:0.0,..config()}] {
        assert!(reoptimize_with_search(&instance,&lifted,&seed,cfg,23,|_,_| panic!()).is_err());
    }
    Ok(())
}

#[test]
fn infeasible_returned_candidate_is_rejected_even_if_backend_claims_success() -> Result<()> {
    let (instance,seed)=chain(Sense::Minimize);
    let structure=classify(&instance)?; let lifted=LiftedModel::build(&instance,&structure,None);
    let result=reoptimize_with_search(&instance,&lifted,&seed,config(),23,|_,fixes| {
        let mut report=mock_report(&instance,fixes,Termination::Feasible)?;
        report.incumbent=Some(seed.clone()); report.objective=Some(-1e100); Ok(report)
    })?;
    assert_eq!(result.diagnostics.termination,RestrictedReoptTermination::FinalValidationFailed);
    assert!(result.incumbent.is_none()); assert_eq!(result.diagnostics.objective,None);
    Ok(())
}

#[test]
fn globally_feasible_candidate_outside_restricted_exterior_is_rejected() -> Result<()> {
    let (instance,seed)=chain(Sense::Minimize);
    let structure=classify(&instance)?; let lifted=LiftedModel::build(&instance,&structure,None);
    let result=reoptimize_with_search(&instance,&lifted,&seed,config(),23,|_,fixes| {
        let mut candidate=seed.clone();
        for id in [17,203,901] {candidate.entries.insert(id,0.0);}
        for id in [105,204,999] {candidate.entries.insert(id,1.0);}
        assert!(instance.evaluate(&candidate,ATol::new(FEASIBILITY_TOL)?)?.feasible());
        let mut report=mock_report(&instance,fixes,Termination::Feasible)?;
        report.incumbent=Some(candidate); Ok(report)
    })?;
    assert_eq!(result.diagnostics.termination,RestrictedReoptTermination::FinalValidationFailed);
    assert!(result.incumbent.is_none());
    Ok(())
}

#[test]
fn limits_retry_with_larger_budgets_but_proven_identical_neighborhood_is_not_repeated() -> Result<()> {
    let (instance,seed)=chain(Sense::Minimize);
    let structure=classify(&instance)?; let lifted=LiftedModel::build(&instance,&structure,None);
    let cfg=RestrictedReoptConfig {max_blocks:1,max_free_variables:2,..config()};
    for termination in [Termination::NodeLimit,Termination::LpLimit,Termination::Infeasible] {
        let mut nodes=Vec::new();
        let result=reoptimize_with_search(&instance,&lifted,&seed,cfg,23,|options,fixes| {
            nodes.push(options.node_limit.unwrap());
            assert!(options.time_limit>0.0 && options.time_limit<=cfg.max_attempt_seconds);
            mock_report(&instance,fixes,termination)
        })?;
        assert!(result.incumbent.is_none());
        if termination==Termination::Infeasible {
            assert_eq!(nodes.len(),1);
            assert_eq!(result.diagnostics.attempts[1].termination,"duplicate_proven_infeasible");
        } else {assert_eq!(nodes,vec![256,512,1024]);}
    }
    Ok(())
}

#[test]
fn backend_error_is_diagnostic_and_never_a_global_infeasibility_claim() -> Result<()> {
    let (instance,seed)=chain(Sense::Minimize);
    let structure=classify(&instance)?; let lifted=LiftedModel::build(&instance,&structure,None);
    let result=reoptimize_with_search(&instance,&lifted,&seed,config(),23,
        |_,_| anyhow::bail!("injected LP error"))?;
    assert_eq!(result.diagnostics.termination,RestrictedReoptTermination::SearchFailure);
    assert!(result.diagnostics.attempts[0].message.as_ref().unwrap().contains("injected LP error"));
    assert!(result.incumbent.is_none());
    assert_eq!(result.diagnostics.to_json()["global_bound_exported"],false);
    Ok(())
}

#[test]
fn last_attempt_can_release_disconnected_blocks_within_caps() -> Result<()> {
    let (instance,seed)=chain(Sense::Minimize);
    let structure=classify(&instance)?; let lifted=LiftedModel::build(&instance,&structure,None);
    let problem=Problem::build(&instance,&lifted,&seed)?;
    let cfg=RestrictedReoptConfig {max_attempts:3,allow_full_release:true,..config()};
    let p=plan(&problem,cfg,2,23,Instant::now())?;
    assert_eq!(p.selected.len(),4); assert_eq!(p.free_variables,8);
    assert!(problem.fixings(&seed,&p.selected).is_empty());
    Ok(())
}

#[test]
fn tie_diversification_is_seeded_and_attempt_zero_is_canonical() -> Result<()> {
    let instance=model(&[(17,1,0),(105,1,1),(203,2,0),(204,2,1)],&[],vec![
        owner(10,1,&[17,105]),owner(20,2,&[203,204]),
        row(30,false,&[(17,2.0),(203,2.0)],2.0)],&[],Sense::Minimize);
    let seed=state(&[(17,1.0),(105,0.0),(203,1.0),(204,0.0)]);
    let structure=classify(&instance)?; let lifted=LiftedModel::build(&instance,&structure,None);
    let problem=Problem::build(&instance,&lifted,&seed)?;
    let cfg=RestrictedReoptConfig {max_blocks:1,max_free_variables:2,diversify_ties:true,..config()};
    let canonical=plan(&problem,cfg,0,0,Instant::now())?.selected;
    let mut variants=BTreeSet::new();
    for seed in 0..32 {
        assert_eq!(plan(&problem,cfg,0,seed,Instant::now())?.selected,canonical);
        let a=plan(&problem,cfg,1,seed,Instant::now())?;
        let b=plan(&problem,cfg,1,seed,Instant::now())?;
        assert_eq!(a.selected,b.selected);
        variants.insert(a.selected.into_iter().collect::<Vec<_>>());
    }
    assert_eq!(variants.len(),2);
    Ok(())
}

#[test]
fn invariant_job_contribution_does_not_fake_row_repair_capacity() -> Result<()> {
    let instance=model(&[(17,1,0),(105,1,1)],&[],vec![owner(10,1,&[17,105]),
        row(20,false,&[(17,2.0),(105,2.0)],1.5)],&[],Sense::Minimize);
    let seed=state(&[(17,1.0),(105,0.0)]);
    let structure=classify(&instance)?; let lifted=LiftedModel::build(&instance,&structure,None);
    let result=reoptimize_with_search(&instance,&lifted,&seed,config(),23,
        |_,_| panic!("No choice of start can lower this row's activity"))?;
    assert!(result.incumbent.is_none());
    assert_eq!(result.diagnostics.termination,RestrictedReoptTermination::NeighborhoodLimit);
    Ok(())
}

#[test]
fn row_interval_matches_enumeration_for_a_signed_choice_group() -> Result<()> {
    let instance=model(&[(17,1,0),(105,1,1),(203,1,2)],&[],vec![
        owner(10,1,&[17,105,203]),row(20,false,&[(17,-3.0),(105,2.0)],-1.0)],&[],Sense::Minimize);
    let seed=state(&[(17,0.0),(105,1.0),(203,0.0)]);
    let structure=classify(&instance)?; let lifted=LiftedModel::build(&instance,&structure,None);
    let problem=Problem::build(&instance,&lifted,&seed)?;
    let row=structure.rows.iter().position(|r|r.constraint_id==20).unwrap();
    let effect=problem.blocks[0].effects.iter().find(|e|e.row==row).unwrap();
    assert_eq!(problem.activities[row]+effect.lower_delta,-3.0);
    assert_eq!(problem.activities[row]+effect.upper_delta,2.0);
    // The third option's absent coefficient must be considered as zero.
    let values:Vec<_>=[17,105,203].iter().map(|id|
        structure.rows[row].terms.iter().find(|(v,_)|v==id).map_or(0.0,|(_,a)|*a)).collect();
    assert_eq!(values.iter().copied().fold(f64::INFINITY,f64::min),-3.0);
    Ok(())
}

#[test]
fn accepted_candidate_objective_is_recomputed_instead_of_trusting_backend() -> Result<()> {
    let (instance,seed)=chain(Sense::Minimize);
    let structure=classify(&instance)?; let lifted=LiftedModel::build(&instance,&structure,None);
    let cfg=RestrictedReoptConfig {max_attempts:1,initial_max_blocks:4,
        initial_max_free_variables:8,allow_full_release:true,..config()};
    let result=reoptimize_with_search(&instance,&lifted,&seed,cfg,23,|_,fixes| {
        assert!(fixes.is_empty());
        let mut candidate=seed.clone();
        for id in [17,203,901] {candidate.entries.insert(id,0.0);}
        for id in [105,204,999] {candidate.entries.insert(id,1.0);}
        let mut report=mock_report(&instance,fixes,Termination::Feasible)?;
        report.incumbent=Some(candidate); report.objective=Some(-1e100); Ok(report)
    })?;
    assert!(result.incumbent.is_some());
    assert_eq!(result.diagnostics.objective,Some(11.0));
    Ok(())
}

#[test]
fn fixed_infeasible_exterior_has_no_movable_blocks_and_no_lp_call() -> Result<()> {
    let instance=model(&[],&[17],vec![row(20,false,&[(17,-1.0)],-0.5)],
        &[(17,0.0,0.0)],Sense::Minimize);
    let seed=state(&[(17,0.0)]);
    let structure=classify(&instance)?; let lifted=LiftedModel::build(&instance,&structure,None);
    let result=reoptimize_with_search(&instance,&lifted,&seed,config(),23,|_,_|panic!())?;
    assert_eq!(result.diagnostics.termination,RestrictedReoptTermination::NoMovableBlocks);
    assert!(result.incumbent.is_none()); assert!(result.diagnostics.attempts.is_empty());
    Ok(())
}
