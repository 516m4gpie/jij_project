//! Root restrictions, proof scope and first-feasible stopping regressions.
use super::*;
use ommx::{Bound, Constraint, DecisionVariable, Function, coeff, linear};

fn choice(sense: Sense, fixed_first: Option<f64>) -> Instance {
    let mut x = DecisionVariable::binary(17.into());
    if let Some(v) = fixed_first {
        x = x.with_bound(Bound::new(v, v).unwrap(), ATol::default()).unwrap();
    }
    let row = Constraint::equal_to_zero(10.into(),
        Function::from(linear!(17) + linear!(105) + coeff!(-1.0)));
    Instance::new(sense,
        Function::from(coeff!(2.0) * linear!(17) + coeff!(5.0) * linear!(105) + coeff!(7.0)),
        [(17.into(), x), (105.into(), DecisionVariable::binary(105.into()))].into_iter().collect(),
        [(row.id, row)].into_iter().collect()).unwrap()
}
fn options() -> Options { Options { time_limit: 30.0, node_limit: None, seed: 23 } }
fn assignment(x: f64, y: f64) -> State { State::from(HashMap::from([(17, x), (105, y)])) }

#[test]
fn restricted_optimum_has_local_scope_and_full_search_can_improve_it() -> Result<()> {
    for sense in [Sense::Minimize, Sense::Maximize] {
        let instance = choice(sense, None);
        let fix = if sense == Sense::Minimize { 0.0 } else { 1.0 };
        let local = solve_with_options_and_fixings(&instance, options(), &Bounds::from([(17, (fix, fix))]))?;
        assert_eq!(local.scope, SearchScope::RootRestricted);
        assert_eq!(local.root_fixed_variables, 1);
        assert_eq!(local.termination, Termination::Optimal);
        assert_eq!(local.to_json()["bound_scope"], "restricted_neighborhood");
        let global = solve_with_options_and_incumbent(&instance, options(), local.incumbent.as_ref())?;
        assert_eq!(global.scope, SearchScope::OriginalModel);
        assert_eq!(global.root_fixed_variables, 0);
        assert_eq!(global.objective, Some(if sense == Sense::Minimize { 9.0 } else { 12.0 }));
        assert_ne!(local.objective, global.objective);
    }
    Ok(())
}

#[test]
fn reusable_workspace_resets_all_exterior_fixings_between_searches() -> Result<()> {
    let instance = choice(Sense::Minimize, None);
    let mut workspace = RestrictedSearch::new(&instance)?;
    for (fix, objective) in [(0.0, 12.0), (1.0, 9.0), (0.0, 12.0)] {
        let report = workspace.solve(options(), &Bounds::from([(17, (fix, fix))]), SearchGoal::FirstFeasible)?;
        assert_eq!(report.objective, Some(objective));
        assert_eq!(report.termination, Termination::Feasible);
        assert!(!report.stats.warm_start_accepted);
        assert_eq!(report.best_bound, None);
        assert_eq!(report.relative_gap, None);
    }
    Ok(())
}

#[test]
fn root_fixings_reject_unknown_fractional_nonfinite_and_bound_conflicting_values() {
    let instance = choice(Sense::Minimize, None);
    for fixes in [
        Bounds::from([(999, (0.0, 0.0))]), Bounds::from([(17, (0.5, 0.5))]),
        Bounds::from([(17, (0.0, 1.0))]), Bounds::from([(17, (f64::NAN, f64::NAN))]),
        Bounds::from([(17, (f64::INFINITY, f64::INFINITY))]),
    ] {
        assert!(find_feasible_with_options_and_fixings(&instance, options(), &fixes).is_err());
    }
    let instance = choice(Sense::Minimize, Some(0.0));
    assert!(solve_with_options_and_fixings(&instance, options(), &Bounds::from([(17, (1.0, 1.0))])).is_err());
}

#[test]
fn zero_time_or_nodes_does_not_turn_the_exterior_into_an_incumbent() -> Result<()> {
    let instance = choice(Sense::Minimize, None);
    for config in [Options { time_limit: 0.0, ..options() }, Options { node_limit: Some(0), ..options() }] {
        let report = find_feasible_with_options_and_fixings(&instance, config, &Bounds::from([(17, (0.0, 0.0))]))?;
        assert!(report.incumbent.is_none());
        assert_eq!(report.stats.lp_solves, 0);
        assert_eq!(report.best_bound, None);
        assert!(!report.stats.warm_start_accepted);
    }
    Ok(())
}

#[test]
fn first_feasible_stops_before_a_better_unexplored_sibling() -> Result<()> {
    // min x + 2y, x+y >= .4. DFS first explores x=0, then y=0 (infeasible),
    // then y=1. The better x=1 branch must remain unexplored in feasibility mode.
    let row = Constraint::less_than_or_equal_to_zero(10.into(),
        Function::from(-linear!(17) - linear!(105) + coeff!(0.4)));
    let instance = Instance::new(Sense::Minimize,
        Function::from(linear!(17) + coeff!(2.0) * linear!(105)),
        [(17.into(), DecisionVariable::binary(17.into())),
         (105.into(), DecisionVariable::binary(105.into()))].into_iter().collect(),
        [(row.id, row)].into_iter().collect())?;
    let mut calls = 0;
    let report = search_with_root_bounds(&instance, options(), Instant::now(), None,
        &Bounds::new(), SearchGoal::FirstFeasible, SearchScope::RootRestricted, |bounds, _| {
            calls += 1;
            assert_ne!(bounds.get(&17), Some(&(1.0, 1.0)), "Better sibling must not be visited");
            let values = match (bounds.get(&17), bounds.get(&105)) {
                (None, None) => Some((0.4, 0.0)),
                (Some(&(0.0, 0.0)), None) => Some((0.0, 0.4)),
                (Some(&(0.0, 0.0)), Some(&(0.0, 0.0))) => None,
                (Some(&(0.0, 0.0)), Some(&(1.0, 1.0))) => Some((0.0, 1.0)),
                _ => panic!("Unexpected node: {bounds:?}"),
            };
            Ok(match values {
                Some((x, y)) => LpResult { status: LpStatus::Optimal, objective: Some(x + 2.0*y),
                    values: HashMap::from([(17, x), (105, y)]) },
                None => LpResult { status: LpStatus::Infeasible, objective: None, values: HashMap::new() },
            })
        })?;
    assert_eq!(calls, 4);
    assert_eq!(report.termination, Termination::Feasible);
    assert_eq!(report.objective, Some(2.0));
    assert_eq!(report.incumbent.unwrap().entries, assignment(0.0, 1.0).entries);
    assert!(report.unresolved_nodes > 0);
    assert_eq!(report.best_bound, None);
    Ok(())
}

#[test]
fn backend_that_ignores_root_fixings_cannot_supply_a_candidate() -> Result<()> {
    let instance = choice(Sense::Minimize, None);
    let fixes = Bounds::from([(17, (0.0, 0.0))]);
    let report = search_with_root_bounds(&instance, options(), Instant::now(), None,
        &fixes, SearchGoal::FirstFeasible, SearchScope::RootRestricted, |bounds, _| {
            assert_eq!(bounds, &fixes);
            Ok(LpResult { status: LpStatus::Optimal, objective: Some(9.0),
                values: assignment(1.0, 0.0).entries })
        })?;
    assert_eq!(report.termination, Termination::NumericalFailure);
    assert!(report.incumbent.is_none());
    Ok(())
}

#[test]
fn restricted_infeasibility_and_lp_limit_are_distinct() -> Result<()> {
    let instance = choice(Sense::Minimize, None);
    let fixes = Bounds::from([(17, (0.0, 0.0)), (105, (0.0, 0.0))]);
    let infeasible = find_feasible_with_options_and_fixings(&instance, options(), &fixes)?;
    assert_eq!(infeasible.termination, Termination::Infeasible);
    assert_eq!(infeasible.scope, SearchScope::RootRestricted);
    let limited = search_with_root_bounds(&instance, options(), Instant::now(), None,
        &fixes, SearchGoal::FirstFeasible, SearchScope::RootRestricted, |_, _| {
            Ok(LpResult { status: LpStatus::Limit, objective: None, values: HashMap::new() })
        })?;
    assert_eq!(limited.termination, Termination::LpLimit);
    assert_eq!(limited.unresolved_nodes, 1);
    assert_eq!(limited.best_bound, None);
    assert!(solve_with_options(&instance, options())?.incumbent.is_some());
    Ok(())
}

#[test]
fn warm_start_must_also_satisfy_root_fixings() {
    let instance = choice(Sense::Minimize, None);
    assert!(search_with_root_bounds(&instance, options(), Instant::now(), Some(&assignment(1.0, 0.0)),
        &Bounds::from([(17, (0.0, 0.0))]), SearchGoal::FirstFeasible, SearchScope::RootRestricted,
        |_, _| panic!("Invalid warm start must fail before LP")).is_err());
}
