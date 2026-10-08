//! Exact-search contracts; tiny exhaustive enumeration is independent of B&B.
use super::*;
use ommx::{Constraint, ConstraintID, DecisionVariable, Function, VariableID, coeff, linear};
use std::collections::BTreeMap;

fn tiny(sense: Sense, rhs: f64) -> Instance {
    let sign = if sense == Sense::Minimize { 1.0 } else { -1.0 };
    let mut row = Function::from(-linear!(17) - linear!(105));
    if rhs != 0.0 {
        row += Function::from(coeff!(rhs));
    }
    Instance::new(
        sense,
        Function::from(coeff!(sign) * (linear!(17) + linear!(105)) + coeff!(3.0)),
        BTreeMap::from([
            (VariableID::from(17), DecisionVariable::binary(17.into())),
            (VariableID::from(105), DecisionVariable::binary(105.into())),
        ]),
        BTreeMap::from([(
            ConstraintID::from(0),
            Constraint::less_than_or_equal_to_zero(0.into(), row),
        )]),
    )
    .unwrap()
}

fn enumerate(instance: &Instance) -> Option<f64> {
    let ids: Vec<_> = instance
        .decision_variables()
        .keys()
        .map(|id| id.into_inner())
        .collect();
    let sign = if instance.sense() == Sense::Minimize {
        1.0
    } else {
        -1.0
    };
    (0..(1_u64 << ids.len()))
        .filter_map(|mask| {
            let state = State::from(
                ids.iter()
                    .enumerate()
                    .map(|(i, &id)| (id, ((mask >> i) & 1) as f64))
                    .collect::<HashMap<_, _>>(),
            );
            let s = instance
                .evaluate(&state, ATol::new(FEASIBILITY_TOL).unwrap())
                .unwrap();
            s.feasible().then_some(sign * s.objective())
        })
        .min_by(f64::total_cmp)
        .map(|v| sign * v)
}

fn optimal(objective: f64, x: f64, y: f64) -> Result<LpResult> {
    Ok(LpResult {
        status: LpStatus::Optimal,
        objective: Some(objective),
        values: HashMap::from([(17, x), (105, y)]),
    })
}

// Compare both objective senses, signed rows and sparse IDs with all binary assignments.
#[test]
fn deterministic_random_binary_models_match_exhaustive_oracle() -> Result<()> {
    let mut rng = 71_u64;
    let mut next = || {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        (rng >> 33) as i64
    };
    for k in 0..32 {
        let ids = [17_u64, 105, 1007, 5001, 9007];
        let variables = ids
            .iter()
            .map(|&id| (id.into(), DecisionVariable::binary(id.into())))
            .collect();
        let mut objective = Function::from(coeff!(7.0));
        for &id in &ids {
            let c = (next() % 11 - 5) as f64;
            if c != 0.0 {
                objective += Function::from(coeff!(c) * linear!(id));
            }
        }
        let mut rows = BTreeMap::new();
        for row in 0_u64..5 {
            let mut f = Function::from(coeff!((next() % 7 - 3) as f64 + 0.5));
            for &id in &ids {
                let c = (next() % 7 - 3) as f64;
                if c != 0.0 {
                    f += Function::from(coeff!(c) * linear!(id));
                }
            }
            rows.insert(
                row.into(),
                Constraint::less_than_or_equal_to_zero(row.into(), f),
            );
        }
        let sense = if k % 2 == 0 {
            Sense::Minimize
        } else {
            Sense::Maximize
        };
        let instance = Instance::new(sense, objective, variables, rows)?;
        let oracle = enumerate(&instance);
        let r = solve_with_report(&instance, 5.0, 23)?;
        assert_eq!(r.objective, oracle, "case {k}");
        assert_eq!(
            r.termination,
            if oracle.is_some() {
                Termination::Optimal
            } else {
                Termination::Infeasible
            }
        );
    }
    Ok(())
}

// Only an optimal LP gives a pruning bound; interrupted descendants retain the parent bound.
#[test]
fn interrupted_lp_cannot_prune_or_supply_a_bound() -> Result<()> {
    for status in [
        LpStatus::Limit,
        LpStatus::Unbounded,
        LpStatus::UnboundedOrInfeasible,
    ] {
        let mut status = Some(status);
        let r = search(
            &tiny(Sense::Minimize, 1.5),
            Options {
                time_limit: 5.0,
                node_limit: None,
                seed: 23,
            },
            Instant::now(),
            |_, _| {
                Ok(LpResult {
                    status: status.take().unwrap(),
                    objective: Some(999999.0),
                    values: HashMap::new(),
                })
            },
        )?;
        assert_ne!(r.termination, Termination::Infeasible);
        assert_eq!(r.unresolved_nodes, 1);
        assert!(r.best_bound.is_none());
    }
    let mut calls = 0;
    let r = search(
        &tiny(Sense::Minimize, 1.5),
        Options {
            time_limit: 5.0,
            node_limit: None,
            seed: 23,
        },
        Instant::now(),
        |_, _| {
            calls += 1;
            if calls == 1 {
                optimal(4.5, 0.5, 1.0)
            } else {
                Ok(LpResult {
                    status: LpStatus::Limit,
                    objective: Some(999999.0),
                    values: HashMap::new(),
                })
            }
        },
    )?;
    assert_eq!(r.best_bound, Some(4.5));
    assert_eq!(r.unresolved_nodes, 2);
    Ok(())
}

// An integral-looking but invalid LP state must not become a feasible leaf or proof.
#[test]
fn malformed_and_rounded_infeasible_candidates_remain_unresolved() -> Result<()> {
    for (x, y) in [(0.0, 0.0), (f64::NAN, 1.0), (2.0, 1.0)] {
        let r = search(
            &tiny(Sense::Minimize, 1.5),
            Options {
                time_limit: 5.0,
                node_limit: None,
                seed: 23,
            },
            Instant::now(),
            |_, _| optimal(3.0, x, y),
        )?;
        assert_eq!(r.termination, Termination::NumericalFailure);
        assert_eq!(r.unresolved_nodes, 1);
        assert!(r.incumbent.is_none());
    }
    Ok(())
}

// Distinguish a proved infeasible model from an unsearched model at zero budget.
#[test]
fn infeasibility_is_not_timeout() -> Result<()> {
    let instance = tiny(Sense::Minimize, 2.5);
    let r = solve_with_report(&instance, 5.0, 23)?;
    assert_eq!(r.termination, Termination::Infeasible);
    assert!(r.incumbent.is_none());
    let r = solve_with_report(&instance, 0.0, 23)?;
    assert_eq!(r.termination, Termination::TimeLimit);
    assert_eq!(r.unresolved_nodes, 1);
    assert_eq!(r.stats.lp_solves, 0);
    assert!(r.best_bound.is_none());
    assert!(crate::solve(&instance, 0.0, 23).is_err());
    Ok(())
}
