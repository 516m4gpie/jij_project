//! Warm-start and cold-start regression tests.
use super::*;
use ommx::{Bound, Constraint, DecisionVariable, Function, coeff, linear};

fn model(sense: Sense, fixed_first: Option<f64>) -> Instance {
    let mut first = DecisionVariable::binary(17.into());
    if let Some(value) = fixed_first {
        first = first
            .with_bound(Bound::new(value, value).unwrap(), ATol::default())
            .unwrap();
    }
    let mut expression = Function::from(linear!(17) + linear!(105));
    expression += Function::from(coeff!(-1.0));
    let constraint = Constraint::equal_to_zero(10.into(), expression);
    let mut objective = Function::from(coeff!(2.0) * linear!(17) + coeff!(5.0) * linear!(105));
    objective += Function::from(coeff!(7.0));
    Instance::new(
        sense,
        objective,
        [
            (17.into(), first),
            (105.into(), DecisionVariable::binary(105.into())),
        ]
        .into_iter()
        .collect(),
        [(constraint.id, constraint)].into_iter().collect(),
    )
    .unwrap()
}

fn assignment(first: f64, second: f64) -> State {
    State::from(HashMap::from([(17, first), (105, second)]))
}

fn options() -> Options {
    Options {
        time_limit: 60.0,
        node_limit: None,
        seed: 23,
    }
}

#[test]
fn warm_start_zero_budget_returns_seed_without_claiming_optimality_or_a_bound() -> Result<()> {
    for sense in [Sense::Minimize, Sense::Maximize] {
        let instance = model(sense, None);
        let seed = assignment(1.0, 0.0);
        let report = solve_with_report_and_incumbent(&instance, 0.0, 23, Some(&seed))?;
        assert_eq!(report.termination, Termination::TimeLimit);
        assert_eq!(report.incumbent.unwrap().entries, seed.entries);
        assert_eq!(report.objective, Some(9.0)); // evaluated objective includes constant
        assert!(report.stats.warm_start_accepted);
        assert_eq!(report.stats.incumbent_updates, 1);
        assert_eq!(report.stats.lp_solves, 0);
        assert_eq!(report.unresolved_nodes, 1);
        assert_eq!(report.best_bound, None);
        assert_eq!(report.relative_gap, None);
    }
    Ok(())
}

#[test]
fn warm_start_is_kept_at_a_zero_node_limit() -> Result<()> {
    let instance = model(Sense::Minimize, None);
    let seed = assignment(1.0, 0.0);
    let mut config = options();
    config.node_limit = Some(0);
    let report = search_with_incumbent(&instance, config, Instant::now(), Some(&seed), |_, _| {
        panic!("No LP may be called at zero node limit")
    })?;
    assert_eq!(report.termination, Termination::NodeLimit);
    assert_eq!(report.objective, Some(9.0));
    assert_eq!(report.incumbent.unwrap().entries, seed.entries);
    Ok(())
}

#[test]
fn warm_start_rejects_malformed_or_infeasible_seeds_before_search() {
    let instance = model(Sense::Minimize, None);
    let bad = [
        State::from(HashMap::from([(17, 1.0)])),
        State::from(HashMap::from([(17, 1.0), (999, 0.0)])),
        State::from(HashMap::from([(17, 1.0), (105, 0.0), (999, 0.0)])),
        assignment(f64::NAN, 0.0),
        assignment(f64::INFINITY, 0.0),
        assignment(0.5, 0.5),
        assignment(1.0, 1.0),
        assignment(0.0, 0.0),
    ];
    for seed in bad {
        assert!(solve_with_report_and_incumbent(&instance, 0.0, 23, Some(&seed)).is_err());
    }
    let bounded = model(Sense::Minimize, Some(0.0));
    assert!(
        solve_with_report_and_incumbent(&bounded, 0.0, 23, Some(&assignment(1.0, 0.0))).is_err()
    );
}

#[test]
fn warm_start_prunes_at_the_root_in_both_objective_senses() -> Result<()> {
    // Real tiny LPs: the optimal LP bound equals the supplied feasible incumbent.
    for sense in [Sense::Minimize, Sense::Maximize] {
        let instance = model(sense, None);
        let seed = if sense == Sense::Minimize {
            assignment(1.0, 0.0)
        } else {
            assignment(0.0, 1.0)
        };
        let report = solve_with_report_and_incumbent(&instance, 60.0, 23, Some(&seed))?;
        assert_eq!(report.termination, Termination::Optimal);
        assert_eq!(report.incumbent.unwrap().entries, seed.entries);
        assert_eq!(report.stats.pruned_bound, 1);
        assert_eq!(report.stats.branches, 0);
        assert_eq!(report.stats.incumbent_updates, 1);
        assert_eq!(report.relative_gap, Some(0.0));
    }
    Ok(())
}

#[test]
fn warm_start_does_not_fix_variables_and_can_be_improved_in_both_senses() -> Result<()> {
    for sense in [Sense::Minimize, Sense::Maximize] {
        let instance = model(sense, None);
        let seed = if sense == Sense::Minimize {
            assignment(0.0, 1.0)
        } else {
            assignment(1.0, 0.0)
        };
        let report = solve_with_report_and_incumbent(&instance, 60.0, 23, Some(&seed))?;
        assert_eq!(report.termination, Termination::Optimal);
        assert_eq!(report.stats.incumbent_updates, 2);
        let objective = if sense == Sense::Minimize { 9.0 } else { 12.0 };
        assert_eq!(report.objective, Some(objective));
        assert_ne!(report.incumbent.unwrap().entries, seed.entries);
    }
    Ok(())
}

#[test]
fn warm_start_survives_an_lp_error_without_a_false_proof() -> Result<()> {
    let instance = model(Sense::Minimize, None);
    let seed = assignment(1.0, 0.0);
    let report =
        search_with_incumbent(&instance, options(), Instant::now(), Some(&seed), |_, _| {
            anyhow::bail!("Injected LP failure")
        })?;
    assert_eq!(report.termination, Termination::LpFailure);
    assert_eq!(report.incumbent.unwrap().entries, seed.entries);
    assert_eq!(report.objective, Some(9.0));
    assert_eq!(report.best_bound, None);
    assert_eq!(report.relative_gap, None);
    assert_eq!(report.unresolved_nodes, 1);
    Ok(())
}

#[test]
fn warm_start_none_preserves_the_original_cold_zero_budget_behavior() -> Result<()> {
    let instance = model(Sense::Minimize, None);
    for report in [
        solve_with_report(&instance, 0.0, 23)?,
        solve_with_report_and_incumbent(&instance, 0.0, 23, None)?,
    ] {
        assert_eq!(report.termination, Termination::TimeLimit);
        assert!(report.incumbent.is_none());
        assert_eq!(report.objective, None);
        assert!(!report.stats.warm_start_accepted);
        assert_eq!(report.stats.incumbent_updates, 0);
        assert_eq!(report.stats.nodes, 0);
        assert_eq!(report.stats.lp_solves, 0);
        assert_eq!(report.unresolved_nodes, 1);
        assert_eq!(report.best_bound, None);
        assert_eq!(report.relative_gap, None);
    }
    Ok(())
}

#[test]
fn cold_options_and_none_find_the_same_optimum_in_both_senses() -> Result<()> {
    for sense in [Sense::Minimize, Sense::Maximize] {
        let instance = model(sense, None);
        let cold = solve_with_options(&instance, options())?;
        let optional = solve_with_options_and_incumbent(&instance, options(), None)?;
        assert_eq!(
            cold.incumbent.as_ref().unwrap().entries,
            optional.incumbent.as_ref().unwrap().entries
        );
        assert_eq!(cold.stats.nodes, optional.stats.nodes);
        assert_eq!(cold.stats.lp_solves, optional.stats.lp_solves);
        let objective = if sense == Sense::Minimize { 9.0 } else { 12.0 };
        for report in [cold, optional] {
            assert_eq!(report.termination, Termination::Optimal);
            assert_eq!(report.objective, Some(objective));
            assert_eq!(report.best_bound, Some(objective));
            assert_eq!(report.relative_gap, Some(0.0));
            assert!(!report.stats.warm_start_accepted);
            assert_eq!(report.stats.incumbent_updates, 1);
            assert!(
                instance
                    .evaluate(report.incumbent.as_ref().unwrap(), ATol::default())?
                    .feasible()
            );
        }
    }
    Ok(())
}

#[test]
fn cold_options_honor_zero_node_limit_without_an_incumbent() -> Result<()> {
    let instance = model(Sense::Minimize, None);
    let mut config = options();
    config.node_limit = Some(0);
    let report = solve_with_options(&instance, config)?;
    assert_eq!(report.termination, Termination::NodeLimit);
    assert!(report.incumbent.is_none());
    assert_eq!(report.objective, None);
    assert!(!report.stats.warm_start_accepted);
    assert_eq!(report.stats.incumbent_updates, 0);
    assert_eq!(report.stats.nodes, 0);
    assert_eq!(report.stats.lp_solves, 0);
    assert_eq!(report.best_bound, None);
    assert_eq!(report.relative_gap, None);
    assert_eq!(report.unresolved_nodes, 1);
    Ok(())
}
