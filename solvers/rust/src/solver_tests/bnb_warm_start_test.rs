//! Incumbent validation and lifetime, independent of heuristic provenance.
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

// Limits and LP failure retain the validated seed without inventing a proof.
#[test]
fn warm_start_survives_limits_and_lp_failure_without_a_false_proof() -> Result<()> {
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
        let options = Options { time_limit: 10.0, node_limit: None, seed: 23 };
        for nodes in [None, Some(0)] {
            let failed = search_with_incumbent(&instance,
                Options { node_limit: nodes, ..options }, Instant::now(), Some(&seed),
                |_, _| anyhow::bail!("Injected LP failure"))?;
            assert_eq!(failed.termination, if nodes.is_some() { Termination::NodeLimit } else { Termination::LpFailure });
            assert_eq!(failed.incumbent.unwrap().entries, seed.entries);
            assert!(failed.best_bound.is_none());
            assert!(failed.relative_gap.is_none());
            assert_eq!(failed.unresolved_nodes, 1);
        }
    }
    Ok(())
}

// Reject wrong IDs, nonbinary/nonfinite values, row violations and conflicting original bounds.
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

// A warm start is an incumbent, not an exterior fixing; a better solution remains reachable.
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
