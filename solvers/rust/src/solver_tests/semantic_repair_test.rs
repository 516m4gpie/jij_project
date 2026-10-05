//! Regression tests for repair, using the existing OMMX builder API.
//! No LP backend is involved. Some fixtures deliberately perturb a constructed
//! selection to exercise repair paths independently of the greedy scoring policy.
use super::*;
use crate::{classify::classify, constructive::construct};
use ommx::{Bound, Constraint, DecisionVariable, Function, VariableID, coeff, linear};
use std::collections::BTreeMap;

fn row(id: u64, equal: bool, terms: &[(u64, f64)], rhs: f64) -> Constraint {
    let mut f = Function::Zero;
    if rhs != 0.0 {
        f += Function::from(coeff!(-rhs));
    }
    for &(id, a) in terms {
        if a != 0.0 {
            f += Function::from(coeff!(a) * linear!(id));
        }
    }
    if equal {
        Constraint::equal_to_zero(id.into(), f)
    } else {
        Constraint::less_than_or_equal_to_zero(id.into(), f)
    }
}

fn model(
    starts: &[(u64, i64, i64)],
    extra_variables: &[(u64, f64)],
    rows: Vec<Constraint>,
    costs: &[(u64, f64)],
    sense: Sense,
) -> Instance {
    let mut variables: BTreeMap<VariableID, DecisionVariable> = starts
        .iter()
        .map(|&(id, j, t)| {
            let mut v = DecisionVariable::binary(id.into());
            v.metadata.name = Some("x".into());
            v.metadata.subscripts = vec![j, t];
            (id.into(), v)
        })
        .collect();
    for &(id, fixed) in extra_variables {
        let v = DecisionVariable::binary(id.into())
            .with_bound(Bound::new(fixed, fixed).unwrap(), ATol::default())
            .unwrap();
        variables.insert(id.into(), v);
    }
    let mut objective = Function::from(coeff!(7.0)); // exercise the constant too
    for &(id, c) in costs {
        objective += Function::from(coeff!(c) * linear!(id));
    }
    Instance::new(
        sense,
        objective,
        variables,
        rows.into_iter().map(|r| (r.id, r)).collect(),
    )
    .unwrap()
}

fn owner(id: u64, job: i64, ids: &[u64]) -> Constraint {
    let mut r = row(
        id,
        true,
        &ids.iter().map(|&id| (id, 1.0)).collect::<Vec<_>>(),
        1.0,
    );
    r.name = Some("one_start_per_order".into());
    r.subscripts = vec![job];
    r
}

fn row_index(view: &LiftedModel<'_>, id: u64) -> usize {
    view.structure()
        .rows
        .iter()
        .position(|r| r.constraint_id == id)
        .unwrap()
}

// Only the input flags/objective are read by repair. Other construction
// diagnostics remain those of the actual constructive pass, as in production.
fn seeded(
    instance: &Instance,
    view: &LiftedModel<'_>,
    choices: &[(i64, i64)],
) -> Result<ConstructedCandidate> {
    let mut c = construct(instance, view)?;
    let costs = objective_costs(instance)?;
    for &(job, time) in choices {
        let from = c.state.selected()[&job].unwrap();
        let to = *view.job_domain(job).unwrap().candidate(time).unwrap();
        if from != to {
            let delta = costs.get(&to.variable_id).copied().unwrap_or(0.0)
                - costs.get(&from.variable_id).copied().unwrap_or(0.0);
            c.state.move_selection(view, job, from, to, delta)?;
        }
    }
    let checked = instance.evaluate(c.state.assignment(), ATol::new(FEASIBILITY_TOL)?)?;
    c.diagnostics.initially_feasible = checked.feasible();
    c.diagnostics.objective = *checked.objective();
    Ok(c)
}

fn assert_consistent(
    instance: &Instance,
    view: &LiftedModel<'_>,
    result: &SemanticRepairResult,
) -> Result<()> {
    let entries = &result.state.assignment().entries;
    for (&job, choice) in view.jobs() {
        let selected = result.state.selected()[&job];
        if let Some(selected) = selected {
            assert_eq!(
                view.job_domain(job).unwrap().candidate(selected.time),
                Some(&selected)
            );
            assert_eq!(entries[&selected.variable_id], 1.0);
            assert_eq!(
                choice
                    .variable_ids
                    .iter()
                    .map(|id| entries[id])
                    .sum::<f64>(),
                1.0
            );
        }
    }
    for (r, row) in view.structure().rows.iter().enumerate() {
        let activity: f64 = row.terms.iter().map(|(id, a)| entries[id] * a).sum();
        assert!((activity - result.state.row_activities()[r]).abs() < 1e-10);
    }
    let checked = instance.evaluate(result.state.assignment(), ATol::new(FEASIBILITY_TOL)?)?;
    assert_eq!(result.diagnostics.final_feasible, checked.feasible());
    assert_eq!(result.diagnostics.final_objective, *checked.objective());
    assert!((result.state.objective() - checked.objective()).abs() < 1e-10);
    assert_eq!(result.feasible_incumbent().is_some(), checked.feasible());
    for movement in &result.diagnostics.moves {
        assert!(movement.normalized_violation_delta < -REPAIR_IMPROVEMENT_EPS);
        assert!(movement.target_violation_after < movement.target_violation_before);
    }
    Ok(())
}

fn packing() -> Instance {
    // Two bins of capacity 3, jobs of weight 1, 2, 3. The unchanged greedy
    // constructor balances 1 and 2 across bins, then overloads the first by 1.
    // Moving the weight-1 job repairs the assignment to loads (3,3).
    model(
        &[
            (17, 1, 0),
            (105, 1, 1),
            (203, 2, 0),
            (204, 2, 1),
            (901, 3, 0),
            (999, 3, 1),
        ],
        &[],
        vec![
            owner(10, 1, &[17, 105]),
            owner(20, 2, &[203, 204]),
            owner(30, 3, &[901, 999]),
            row(40, false, &[(17, 1.0), (203, 2.0), (901, 3.0)], 3.0),
            row(50, false, &[(105, 1.0), (204, 2.0), (999, 3.0)], 3.0),
        ],
        &[],
        Sense::Minimize,
    )
}

#[test]
fn repairs_an_actual_greedy_failure_and_keeps_construction_diagnostics() -> Result<()> {
    let instance = packing();
    let structure = classify(&instance)?;
    let view = LiftedModel::build(&instance, &structure, None);
    let c = construct(&instance, &view)?;
    assert!(c.diagnostics.complete && !c.diagnostics.initially_feasible);
    assert_eq!(c.state.selected()[&1].unwrap().time, 0);
    assert_eq!(c.state.selected()[&2].unwrap().time, 1);
    let result = repair(&instance, &view, c, RepairConfig::default())?;
    assert_eq!(result.diagnostics.termination, RepairTermination::Repaired);
    assert_eq!(result.diagnostics.moves_applied, 1);
    assert_eq!(result.diagnostics.moves[0].job, 1);
    assert!(!result.construction_diagnostics.initially_feasible);
    assert_eq!(result.diagnostics.final_violated_rows, 0);
    assert_consistent(&instance, &view, &result)
}

#[test]
fn feasible_input_is_unchanged_even_with_zero_budget() -> Result<()> {
    let instance = model(
        &[(17, 1, 0), (105, 1, 1)],
        &[],
        vec![owner(10, 1, &[17, 105])],
        &[(17, 2.0)],
        Sense::Minimize,
    );
    let structure = classify(&instance)?;
    let view = LiftedModel::build(&instance, &structure, None);
    let c = construct(&instance, &view)?;
    let before = c.state.assignment().entries.clone();
    let result = repair_with_time_limit(&instance, &view, c, RepairConfig::default(), 0.0)?;
    assert_eq!(
        result.diagnostics.termination,
        RepairTermination::AlreadyFeasible
    );
    assert_eq!(result.state.assignment().entries, before);
    assert_consistent(&instance, &view, &result)
}

#[test]
fn conflict_repair_uses_objective_sense_for_equal_violation_moves() -> Result<()> {
    for sense in [Sense::Minimize, Sense::Maximize] {
        let instance = model(
            &[(17, 1, 0), (105, 1, 1), (203, 2, 0), (204, 2, 1)],
            &[],
            vec![
                owner(10, 1, &[17, 105]),
                owner(20, 2, &[203, 204]),
                row(30, false, &[(17, 1.0), (203, 1.0)], 1.0),
            ],
            &[(105, 2.0), (204, 5.0)],
            sense,
        );
        let structure = classify(&instance)?;
        let view = LiftedModel::build(&instance, &structure, None);
        assert!(view.conflict_group(row_index(&view, 30)).is_some());
        let c = seeded(&instance, &view, &[(1, 0), (2, 0)])?;
        let result = repair(&instance, &view, c, RepairConfig::default())?;
        assert_eq!(result.diagnostics.termination, RepairTermination::Repaired);
        let movement = &result.diagnostics.moves[0];
        if sense == Sense::Minimize {
            assert_eq!(movement.job, 1);
            assert_eq!(movement.objective_damage, 2.0);
            assert_eq!(result.diagnostics.final_objective, 9.0);
        } else {
            assert_eq!(movement.job, 2);
            assert_eq!(movement.objective_damage, -5.0);
            assert_eq!(result.diagnostics.final_objective, 12.0);
        }
        assert_consistent(&instance, &view, &result)?;
    }
    Ok(())
}

#[test]
fn named_cumulative_checkpoints_share_one_canonical_penalty_each() -> Result<()> {
    let mut early = row(20, false, &[(17, 2.0)], 1.0);
    early.name = Some("cumulative_parts_stock".into());
    early.subscripts = vec![7, 0];
    let mut later = row(30, false, &[(17, 2.0), (105, 2.0)], 2.0);
    later.name = Some("cumulative_parts_stock".into());
    later.subscripts = vec![7, 1];
    let instance = model(
        &[(17, 1, 0), (105, 1, 1)],
        &[],
        vec![owner(10, 1, &[17, 105]), early, later],
        &[],
        Sense::Minimize,
    );
    let structure = classify(&instance)?;
    let view = LiftedModel::build(&instance, &structure, None);
    assert_eq!(view.cumulative_checkpoints().len(), 2);
    let c = seeded(&instance, &view, &[(1, 0)])?;
    let result = repair(&instance, &view, c, RepairConfig::default())?;
    assert_eq!(result.diagnostics.termination, RepairTermination::Repaired);
    assert_eq!(result.diagnostics.initial_total_normalized_violation, 0.5);
    assert_eq!(result.diagnostics.moves[0].normalized_violation_delta, -0.5);
    assert_eq!(result.state.selected()[&1].unwrap().time, 1);
    assert_consistent(&instance, &view, &result)
}

#[test]
fn blocked_worst_row_does_not_hide_a_repairable_lesser_row() -> Result<()> {
    let instance = model(
        &[(17, 1, 0), (105, 1, 1), (203, 2, 0), (204, 2, 1)],
        &[],
        vec![
            owner(10, 1, &[17, 105]),
            owner(20, 2, &[203, 204]),
            row(30, false, &[(17, 2.0), (105, 2.0)], 1.0), // unavoidable .5 normalized
            row(40, false, &[(203, 1.0)], 0.75),
        ],
        &[],
        Sense::Minimize,
    );
    let structure = classify(&instance)?;
    let view = LiftedModel::build(&instance, &structure, None);
    let c = seeded(&instance, &view, &[(1, 0), (2, 0)])?;
    let result = repair(&instance, &view, c, RepairConfig::default())?;
    assert_eq!(result.diagnostics.moves_applied, 1);
    assert_eq!(result.diagnostics.moves[0].target_constraint_id, 40);
    assert_eq!(
        result.diagnostics.termination,
        RepairTermination::NoImprovingMove
    );
    assert_eq!(result.diagnostics.final_violated_rows, 1);
    assert!(result.feasible_incumbent().is_none());
    assert_consistent(&instance, &view, &result)
}

#[test]
fn generic_rows_prevent_a_locally_attractive_but_globally_worse_move() -> Result<()> {
    let instance = model(
        &[(17, 1, 0), (105, 1, 1)],
        &[(9001, 0.0)],
        vec![
            owner(10, 1, &[17, 105]),
            row(20, false, &[(17, 1.0)], 0.5),
            row(30, true, &[(105, 1.0), (9001, -1.0)], 0.0),
        ],
        &[],
        Sense::Minimize,
    );
    let structure = classify(&instance)?;
    let view = LiftedModel::build(&instance, &structure, None);
    let c = seeded(&instance, &view, &[(1, 0)])?;
    let before = c.state.assignment().entries.clone();
    let result = repair(&instance, &view, c, RepairConfig::default())?;
    assert_eq!(
        result.diagnostics.termination,
        RepairTermination::NoImprovingMove
    );
    assert_eq!(result.state.assignment().entries, before);
    assert_eq!(result.diagnostics.moves_applied, 0);
    assert_consistent(&instance, &view, &result)
}

#[test]
fn remaining_generic_violation_never_becomes_a_feasible_incumbent() -> Result<()> {
    let instance = model(
        &[(17, 1, 0), (105, 1, 1)],
        &[(9001, 0.0)],
        vec![
            owner(10, 1, &[17, 105]),
            row(20, false, &[(9001, -1.0)], -1.0),
        ],
        &[],
        Sense::Minimize,
    );
    let structure = classify(&instance)?;
    let view = LiftedModel::build(&instance, &structure, None);
    let result = repair(
        &instance,
        &view,
        construct(&instance, &view)?,
        RepairConfig::default(),
    )?;
    assert_eq!(
        result.diagnostics.termination,
        RepairTermination::NoSemanticViolation
    );
    assert!(result.feasible_incumbent().is_none());
    assert_consistent(&instance, &view, &result)
}

#[test]
fn forbidden_and_bound_excluded_starts_cannot_be_used_even_if_cheapest() -> Result<()> {
    let instance = model(
        &[(17, 1, 0), (105, 1, 1), (999, 1, 2)],
        &[],
        vec![
            owner(10, 1, &[17, 105, 999]),
            row(20, false, &[(17, 1.0)], 0.5),
            row(30, false, &[(105, 1.0)], 0.0),
        ],
        &[(999, 10.0)],
        Sense::Minimize,
    );
    let structure = classify(&instance)?;
    let view = LiftedModel::build(&instance, &structure, None);
    assert!(view.is_forbidden_start(105));
    let c = seeded(&instance, &view, &[(1, 0)])?;
    let result = repair(&instance, &view, c, RepairConfig::default())?;
    assert_eq!(result.state.selected()[&1].unwrap().variable_id, 999);
    assert_eq!(result.state.assignment().entries[&105], 0.0);
    assert_consistent(&instance, &view, &result)?;

    // The same remaining alternative can be excluded by a supplied bounds snapshot.
    let bounds = crate::lp::Bounds::from([(999, (0.0, 0.0))]);
    let restricted = LiftedModel::build(&instance, &structure, Some(&bounds));
    let c = construct(&instance, &restricted)?;
    let result = repair(&instance, &restricted, c, RepairConfig::default())?;
    assert_eq!(
        result.diagnostics.termination,
        RepairTermination::NoMovableContributor
    );
    assert_eq!(result.state.assignment().entries[&999], 0.0);
    assert_consistent(&instance, &restricted, &result)
}

#[test]
fn incomplete_construction_is_not_repaired() -> Result<()> {
    let instance = model(
        &[(17, 1, 0), (105, 1, 1)],
        &[],
        vec![
            owner(10, 1, &[17, 105]),
            row(20, false, &[(17, 1.0)], 0.0),
            row(30, false, &[(105, 1.0)], 0.0),
        ],
        &[],
        Sense::Minimize,
    );
    let structure = classify(&instance)?;
    let view = LiftedModel::build(&instance, &structure, None);
    assert!(view.job_domain(1).unwrap().is_empty());
    let result = repair(
        &instance,
        &view,
        construct(&instance, &view)?,
        RepairConfig::default(),
    )?;
    assert_eq!(
        result.diagnostics.termination,
        RepairTermination::IncompleteConstruction
    );
    assert_eq!(result.diagnostics.moves_applied, 0);
    assert!(result.feasible_incumbent().is_none());
    assert_consistent(&instance, &view, &result)
}

#[test]
fn zero_move_and_time_budgets_leave_infeasible_candidates_unchanged() -> Result<()> {
    let instance = packing();
    let structure = classify(&instance)?;
    let view = LiftedModel::build(&instance, &structure, None);
    for timed in [false, true] {
        let c = construct(&instance, &view)?;
        let before = c.state.assignment().entries.clone();
        let result = if timed {
            repair_with_time_limit(&instance, &view, c, RepairConfig::default(), 0.0)?
        } else {
            repair(&instance, &view, c, RepairConfig { max_moves: 0 })?
        };
        assert_eq!(
            result.diagnostics.termination,
            if timed {
                RepairTermination::TimeLimit
            } else {
                RepairTermination::MoveLimit
            }
        );
        assert_eq!(result.state.assignment().entries, before);
        assert_consistent(&instance, &view, &result)?;
    }
    Ok(())
}

#[test]
fn repair_ties_are_deterministic_by_job_then_start_time() -> Result<()> {
    let instance = model(
        &[
            (17, 1, 0),
            (999, 1, 1),
            (105, 1, 2),
            (203, 2, 0),
            (204, 2, 1),
        ],
        &[],
        vec![
            owner(10, 1, &[17, 999, 105]),
            owner(20, 2, &[203, 204]),
            row(30, false, &[(17, 1.0), (203, 1.0)], 1.0),
        ],
        &[],
        Sense::Minimize,
    );
    let structure = classify(&instance)?;
    let view = LiftedModel::build(&instance, &structure, None);
    for _ in 0..3 {
        let c = seeded(&instance, &view, &[(1, 0), (2, 0)])?;
        let result = repair(&instance, &view, c, RepairConfig::default())?;
        assert_eq!(result.diagnostics.moves[0].job, 1);
        assert_eq!(result.diagnostics.moves[0].to.variable_id, 999); // earlier time, larger ID
        assert_consistent(&instance, &view, &result)?;
    }
    Ok(())
}

#[test]
fn rejected_state_move_is_atomic_and_cannot_cross_job_ownership() -> Result<()> {
    let instance = packing();
    let structure = classify(&instance)?;
    let view = LiftedModel::build(&instance, &structure, None);
    let mut c = construct(&instance, &view)?;
    let before = c.state.assignment().entries.clone();
    let activities = c.state.row_activities().to_vec();
    let selected = c.state.selected().clone();
    let objective = c.state.objective();
    let from = c.state.selected()[&1].unwrap();
    let to = *view.job_domain(1).unwrap().candidate(1).unwrap();
    assert!(
        c.state
            .move_selection(&view, 1, from, to, f64::NAN)
            .is_err()
    );
    let wrong_owner = *view.job_domain(2).unwrap().candidate(1).unwrap();
    assert!(
        c.state
            .move_selection(&view, 1, from, wrong_owner, 0.0)
            .is_err()
    );
    assert_eq!(c.state.assignment().entries, before);
    assert_eq!(c.state.row_activities(), activities.as_slice());
    assert_eq!(c.state.selected(), &selected);
    assert_eq!(c.state.objective(), objective);
    Ok(())
}

#[test]
fn move_limit_stops_a_chain_but_success_on_the_last_allowed_move_is_repaired() -> Result<()> {
    let instance = model(
        &[
            (17, 1, 0),
            (105, 1, 1),
            (203, 2, 0),
            (204, 2, 1),
            (301, 3, 0),
            (302, 3, 1),
            (401, 4, 0),
            (402, 4, 1),
        ],
        &[],
        vec![
            owner(10, 1, &[17, 105]),
            owner(20, 2, &[203, 204]),
            owner(30, 3, &[301, 302]),
            owner(40, 4, &[401, 402]),
            row(50, false, &[(17, 1.0), (203, 1.0)], 1.0),
            row(60, false, &[(301, 1.0), (401, 1.0)], 1.0),
        ],
        &[],
        Sense::Minimize,
    );
    let structure = classify(&instance)?;
    let view = LiftedModel::build(&instance, &structure, None);
    for limit in [1, 2] {
        let c = seeded(&instance, &view, &[(1, 0), (2, 0), (3, 0), (4, 0)])?;
        let result = repair(&instance, &view, c, RepairConfig { max_moves: limit })?;
        assert_eq!(result.diagnostics.moves_applied, limit);
        assert_eq!(
            result.diagnostics.termination,
            if limit == 1 {
                RepairTermination::MoveLimit
            } else {
                RepairTermination::Repaired
            }
        );
        assert_consistent(&instance, &view, &result)?;
    }
    Ok(())
}

#[test]
fn forced_one_job_is_never_moved_to_another_start() -> Result<()> {
    let instance = model(
        &[(17, 1, 0), (105, 1, 1)],
        &[],
        vec![owner(10, 1, &[17, 105]), row(20, false, &[(17, 1.0)], 0.5)],
        &[],
        Sense::Minimize,
    );
    let structure = classify(&instance)?;
    let bounds = crate::lp::Bounds::from([(17, (1.0, 1.0))]);
    let view = LiftedModel::build(&instance, &structure, Some(&bounds));
    let c = construct(&instance, &view)?;
    assert_eq!(c.state.selected()[&1].unwrap().variable_id, 17);
    let result = repair(&instance, &view, c, RepairConfig::default())?;
    assert_eq!(
        result.diagnostics.termination,
        RepairTermination::NoMovableContributor
    );
    assert_eq!(result.state.assignment().entries[&17], 1.0);
    assert_consistent(&instance, &view, &result)
}
