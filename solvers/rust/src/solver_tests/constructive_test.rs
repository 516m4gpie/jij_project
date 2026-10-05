use super::*;
use crate::classify::{ConstraintKind, classify};
use ommx::{Bound, Constraint, DecisionVariable, Function, VariableID, coeff, linear};

fn expression(terms: &[(u64, f64)], constant: f64) -> Function {
    let mut f = Function::Zero;
    if constant != 0.0 {
        f += Function::from(coeff!(constant));
    }
    for &(id, a) in terms {
        f += Function::from(coeff!(a) * linear!(id));
    }
    f
}
fn row(id: u64, equal: bool, terms: &[(u64, f64)], rhs: f64) -> Constraint {
    if equal {
        Constraint::equal_to_zero(id.into(), expression(terms, -rhs))
    } else {
        Constraint::less_than_or_equal_to_zero(id.into(), expression(terms, -rhs))
    }
}
fn variables(starts: &[(u64, i64, i64)]) -> BTreeMap<VariableID, DecisionVariable> {
    starts
        .iter()
        .map(|&(id, job, time)| {
            let mut v = DecisionVariable::binary(id.into());
            v.metadata.name = Some("x".into());
            v.metadata.subscripts = vec![job, time];
            (id.into(), v)
        })
        .collect()
}
fn model(
    vars: BTreeMap<VariableID, DecisionVariable>,
    rows: Vec<Constraint>,
    costs: &[(u64, f64)],
    constant: f64,
    sense: Sense,
) -> Instance {
    Instance::new(
        sense,
        expression(costs, constant),
        vars,
        rows.into_iter().map(|r| (r.id, r)).collect(),
    )
    .unwrap()
}
fn two_jobs(rows: Vec<Constraint>, costs: &[(u64, f64)]) -> Instance {
    let mut all = vec![
        row(10, true, &[(17, 2.0), (901, 2.0)], 2.0),
        row(20, true, &[(33, 1.0), (4001, 1.0)], 1.0),
    ];
    all.extend(rows);
    model(
        variables(&[(17, 2, 0), (901, 2, 3), (33, 8, 0), (4001, 8, 3)]),
        all,
        costs,
        7.0,
        Sense::Minimize,
    )
}
fn run(instance: &Instance) -> Result<ConstructedCandidate> {
    let s = classify(instance)?;
    construct(instance, &LiftedModel::build(instance, &s, None))
}
fn chosen(candidate: &ConstructedCandidate, job: i64) -> u64 {
    candidate.state.selected()[&job].unwrap().variable_id
}
fn fix(vars: &mut BTreeMap<VariableID, DecisionVariable>, id: u64, value: f64) -> Result<()> {
    let v = vars
        .remove(&id.into())
        .unwrap()
        .with_bound(Bound::new(value, value)?, ATol::default())?;
    vars.insert(id.into(), v);
    Ok(())
}

// Sparse IDs and scaled assignment rows must expand to exactly one original 1.
#[test]
fn exactly_one_choices_and_original_binary_assignment_agree() -> Result<()> {
    let instance = two_jobs(vec![], &[(17, 5.0), (901, 2.0), (33, -4.0)]);
    let structure = classify(&instance)?;
    let lifted = LiftedModel::build(&instance, &structure, None);
    let candidate = construct(&instance, &lifted)?;
    assert_eq!(candidate.diagnostics.jobs_assigned, 2);
    assert!(candidate.diagnostics.initially_feasible);
    assert_eq!(candidate.state.assignment().entries.len(), 4);
    for job in lifted.jobs().values() {
        let choice = candidate.state.selected()[&job.job].unwrap();
        for &id in &job.variable_ids {
            assert_eq!(
                candidate.state.assignment().entries[&id],
                if id == choice.variable_id { 1.0 } else { 0.0 }
            );
        }
        assert_eq!(
            job.variable_ids
                .iter()
                .map(|id| candidate.state.assignment().entries[id])
                .sum::<f64>(),
            1.0
        );
    }
    assert_eq!(candidate.state.objective(), 5.0); // 7 + 2 - 4
    assert_eq!(candidate.diagnostics.objective, 5.0);
    Ok(())
}

// Original bounds, supplied lifted bounds and standalone fixed-zero rows all win over cost.
#[test]
fn fixed_zero_starts_are_never_selected() -> Result<()> {
    let mut vars = variables(&[(10, 1, 0), (20, 1, 1), (30, 1, 2), (40, 1, 3)]);
    fix(&mut vars, 10, 0.0)?;
    let instance = model(
        vars,
        vec![
            row(1, true, &[(10, 1.0), (20, 1.0), (30, 1.0), (40, 1.0)], 1.0),
            row(2, false, &[(20, 3.0)], 0.0),
        ],
        &[(10, -100.0), (20, -100.0), (30, -100.0), (40, 10.0)],
        0.0,
        Sense::Minimize,
    );
    let structure = classify(&instance)?;
    let bounds = crate::lifted::Bounds::from([(30, (0.0, 0.0))]);
    let lifted = LiftedModel::build(&instance, &structure, Some(&bounds));
    let candidate = construct(&instance, &lifted)?;
    assert_eq!(chosen(&candidate, 1), 40);
    assert_eq!(candidate.diagnostics.fixed_zero_candidates_excluded, 1);
    assert!(candidate.diagnostics.initially_feasible);
    for id in [10, 20, 30] {
        assert_eq!(candidate.state.assignment().entries[&id], 0.0);
    }
    Ok(())
}

// A forced selection occupies capacity before a flexible job chooses its start.
#[test]
fn most_constrained_job_first_and_non_overloading_start_wins() -> Result<()> {
    let mut vars = variables(&[(10, 1, 0), (20, 1, 1), (30, 9, 0)]);
    fix(&mut vars, 30, 1.0)?;
    let instance = model(
        vars,
        vec![
            row(1, true, &[(10, 1.0), (20, 1.0)], 1.0),
            row(2, true, &[(30, 1.0)], 1.0),
            row(3, false, &[(10, 1.0), (30, 1.0)], 1.0),
        ],
        &[(10, -1000.0)],
        0.0,
        Sense::Minimize,
    );
    let result = run(&instance)?;
    assert_eq!(result.diagnostics.job_order, vec![9, 1]);
    assert_eq!(chosen(&result, 1), 20);
    assert!(result.diagnostics.initially_feasible);
    Ok(())
}

// Pressure matters even before either resource would actually overload.
#[test]
fn pressure_prefers_more_remaining_capacity_for_equal_cost() -> Result<()> {
    let instance = model(
        variables(&[(10, 1, 0), (20, 1, 1), (30, 9, 0)]),
        vec![
            row(1, true, &[(10, 1.0), (20, 1.0)], 1.0),
            row(2, true, &[(30, 1.0)], 1.0),
            row(3, false, &[(10, 2.0), (30, 3.0)], 6.0),
            row(4, false, &[(20, 2.0)], 6.0),
        ],
        &[],
        0.0,
        Sense::Minimize,
    );
    let result = run(&instance)?;
    assert_eq!(chosen(&result, 1), 20);
    assert!(result.diagnostics.initially_feasible);
    Ok(())
}

// Sense is applied for ranking only; the reported objective retains its sign/offset.
#[test]
fn objective_influences_choice_for_minimize_and_maximize() -> Result<()> {
    for (sense, expected, objective) in [(Sense::Minimize, 20, -3.0), (Sense::Maximize, 10, 14.0)] {
        let instance = model(
            variables(&[(10, 1, 0), (20, 1, 1)]),
            vec![row(1, true, &[(10, 1.0), (20, 1.0)], 1.0)],
            &[(10, 9.0), (20, -8.0)],
            5.0,
            sense,
        );
        let result = run(&instance)?;
        assert_eq!(chosen(&result, 1), expected);
        assert_eq!(result.state.objective(), objective);
        assert_eq!(result.diagnostics.objective, objective);
    }
    Ok(())
}

// These mixed-sign inequalities have Unknown semantics; algebra must still rank choices.
#[test]
fn unknown_signed_inequality_is_not_ignored() -> Result<()> {
    let instance = two_jobs(
        vec![row(30, false, &[(17, 1.0), (901, -1.0)], 0.0)],
        &[(17, -99.0)],
    );
    let structure = classify(&instance)?;
    assert_eq!(
        structure.rows[2].classification.kind,
        ConstraintKind::Unknown
    );
    let result = run(&instance)?;
    assert_eq!(chosen(&result, 2), 901);
    assert!(result.diagnostics.initially_feasible);
    Ok(())
}

// A generic equality's deficit is included, not treated like an upper capacity.
#[test]
fn generic_equality_deficit_guides_construction() -> Result<()> {
    let instance = two_jobs(
        vec![row(30, true, &[(17, 3.0), (901, -1.0)], -1.0)],
        &[(17, -99.0)],
    );
    let result = run(&instance)?;
    assert_eq!(chosen(&result, 2), 901);
    assert!(result.diagnostics.initially_feasible);
    Ok(())
}

// Replay committed choices and compare every incremental row/objective after every step.
#[test]
fn sparse_incremental_activities_match_full_algebra_at_each_selection() -> Result<()> {
    let instance = two_jobs(
        vec![
            row(30, false, &[(17, 2.5), (33, 1.25), (4001, -0.5)], 4.0),
            row(40, true, &[(901, 3.0), (33, -1.0)], 2.0),
        ],
        &[(17, 0.25), (901, 1.5), (33, -2.0), (4001, 4.0)],
    );
    let structure = classify(&instance)?;
    let result = run(&instance)?;
    let lifted = LiftedModel::build(&instance, &structure, None);
    let rules = row_rules(&lifted);
    let costs = objective_costs(&instance);
    let prepared = prepare_jobs(&lifted, &costs, 1.0, &rules)?;
    let mut state = HeuristicState {
        selected: result.state.selected().keys().map(|&j| (j, None)).collect(),
        values: State::from(
            instance
                .decision_variables()
                .keys()
                .map(|id| (id.into_inner(), 0.0))
                .collect::<HashMap<_, _>>(),
        ),
        objective: 7.0,
        activities: vec![0.0; structure.rows.len()],
    };
    for &j in &result.diagnostics.job_order {
        let start = result.state.selected()[&j].unwrap();
        let job = prepared.iter().find(|job| job.choice.job == j).unwrap();
        let candidate = job.candidates.iter().find(|c| c.start == start).unwrap();
        state.select(job, candidate)?;
        for (r, row) in structure.rows.iter().enumerate() {
            let expected = row
                .terms
                .iter()
                .map(|&(id, a)| a * state.values.entries[&id])
                .sum::<f64>();
            assert!((state.activities[r] - expected).abs() < 1e-12);
            let original = instance.constraints()[&row.constraint_id.into()]
                .function
                .evaluate(&state.values, ATol::default())?;
            // Classification may multiply an equality by -1; its absolute
            // residual still equals that of the original OMMX expression.
            let residual = state.activities[r] - row.rhs;
            if row.equality == Equality::EqualToZero {
                assert!((residual.abs() - original.abs()).abs() < 1e-12);
            } else {
                assert!((residual - original).abs() < 1e-12);
            }
            assert!((state.row_slack(&structure, r) + residual).abs() < 1e-12);
        }
        assert!(
            (state.objective()
                - instance
                    .objective()
                    .evaluate(&state.values, ATol::default())?)
            .abs()
                < 1e-12
        );
    }
    assert_eq!(state.activities, result.state.activities);
    assert_eq!(state.values.entries, result.state.values.entries);
    // The update API cannot accidentally select a second start for one job.
    let j = result.diagnostics.job_order[0];
    let start = result.state.selected()[&j].unwrap();
    let job = prepared.iter().find(|job| job.choice.job == j).unwrap();
    let candidate = job.candidates.iter().find(|c| c.start == start).unwrap();
    assert!(state.select(job, candidate).is_err());
    Ok(())
}

// A full but infeasible candidate is useful for repair, never an incumbent.
#[test]
fn complete_infeasible_assignment_returns_row_diagnostics() -> Result<()> {
    let instance = model(
        variables(&[(10, 1, 0), (20, 2, 0)]),
        vec![
            row(1, true, &[(10, 1.0)], 1.0),
            row(2, true, &[(20, 1.0)], 1.0),
            row(3, false, &[(10, 2.0), (20, 3.0)], 4.0),
        ],
        &[],
        0.0,
        Sense::Minimize,
    );
    let result = run(&instance)?;
    assert!(result.diagnostics.complete);
    assert_eq!(result.diagnostics.jobs_assigned, 2);
    assert!(!result.diagnostics.initially_feasible);
    assert!(result.feasible_incumbent().is_none());
    assert_eq!(result.diagnostics.violated_rows.len(), 1);
    assert_eq!(result.diagnostics.violated_rows[0].constraint_id, 3);
    assert_eq!(result.diagnostics.violated_rows[0].activity, 5.0);
    assert_eq!(result.diagnostics.total_violation, 1.0);
    assert_eq!(result.diagnostics.total_normalized_violation, 0.25);
    Ok(())
}

// Exhausting a job via x=0 rows must report it, not revive a prohibited start.
#[test]
fn exhausted_domain_is_reported_without_selecting_fixed_zero() -> Result<()> {
    let instance = model(
        variables(&[(10, 1, 0), (20, 1, 1)]),
        vec![
            row(1, true, &[(10, 1.0), (20, 1.0)], 1.0),
            row(2, true, &[(10, 1.0)], 0.0),
            row(3, true, &[(20, 1.0)], 0.0),
        ],
        &[],
        0.0,
        Sense::Minimize,
    );
    let result = run(&instance)?;
    assert_eq!(result.diagnostics.unassigned_jobs, vec![1]);
    assert!(!result.diagnostics.complete);
    assert!(result.feasible_incumbent().is_none());
    assert!(
        result
            .state
            .assignment()
            .entries
            .values()
            .all(|&v| v == 0.0)
    );
    Ok(())
}

// Unlifted originals stay present; fixed/default contributions enter the baseline once.
#[test]
fn unlifted_values_and_constant_rows_are_accounted_for() -> Result<()> {
    let mut vars = variables(&[(10, 1, 0), (20, 1, 1)]);
    vars.insert(99.into(), DecisionVariable::binary(99.into()));
    vars.insert(88.into(), DecisionVariable::binary(88.into()));
    fix(&mut vars, 99, 1.0)?;
    let instance = model(
        vars,
        vec![
            row(1, true, &[(10, 1.0), (20, 1.0)], 1.0),
            row(2, false, &[(10, 2.0), (99, 2.0)], 3.0),
            row(3, false, &[], -2.0),
        ],
        &[(99, 6.0), (20, 3.0)],
        5.0,
        Sense::Minimize,
    );
    let result = run(&instance)?;
    assert_eq!(result.diagnostics.unlifted_variables, 2);
    assert_eq!(chosen(&result, 1), 20);
    assert_eq!(result.state.assignment().entries[&99], 1.0);
    assert_eq!(result.state.assignment().entries[&88], 0.0);
    assert_eq!(result.state.objective(), 14.0);
    assert_eq!(result.diagnostics.violated_rows.len(), 1);
    assert_eq!(result.diagnostics.violated_rows[0].constraint_id, 3);
    assert!(!result.diagnostics.initially_feasible);
    Ok(())
}

// Scaling the same row should not change the heuristic's notion of its importance.
#[test]
fn positive_row_scaling_does_not_change_selection() -> Result<()> {
    let mut expected = None;
    for scale in [1e-3, 1.0, 1e6] {
        let instance = two_jobs(
            vec![row(
                30,
                false,
                &[(17, 2.0 * scale), (33, scale)],
                2.0 * scale,
            )],
            &[],
        );
        let result = run(&instance)?;
        let selection = result.state.selected().clone();
        if let Some(ref old) = expected {
            assert_eq!(old, &selection);
        }
        expected = Some(selection);
    }
    Ok(())
}

// Tests the precise primary/secondary formula, with coefficients unequal to one.
#[test]
fn score_uses_normalized_violation_regret_and_quadratic_pressure() -> Result<()> {
    let instance = two_jobs(vec![row(30, false, &[(17, 2.0), (33, 3.0)], 4.0)], &[]);
    let structure = classify(&instance)?;
    let state = HeuristicState {
        selected: BTreeMap::new(),
        values: State::default(),
        objective: 0.0,
        activities: vec![0.0, 0.0, 3.0],
    };
    let lifted = LiftedModel::build(&instance, &structure, None);
    let rules = row_rules(&lifted);
    let c = PreparedCandidate {
        start: StartCandidate {
            time: 0,
            variable_id: 17,
        },
        cost: 0.0,
        regret: 0.25,
        effects: lifted.candidate_effects(17).unwrap(),
    };
    let result = score(&state, &c, &rules)?;
    assert_eq!(result.violation_delta, 0.25); // (5-4)/4
    assert_eq!(result.resource_pressure, 1.0); // (25-9)/16
    assert_eq!(result.secondary(), 1.25);
    Ok(())
}

// Seed-independent constructor plus actual solve() wiring, at zero LP budget.
#[test]
fn deterministic_across_rebuilt_hash_maps_and_solver_seeds() -> Result<()> {
    let instance = two_jobs(vec![row(30, false, &[(17, 1.0), (33, 1.0)], 1.0)], &[]);
    let expected = run(&instance)?;
    for seed in [0, 1, 23, u64::MAX] {
        let repeated = run(&instance)?; // Fresh randomized HashMap hashers each time.
        assert_eq!(
            repeated.state.assignment().entries,
            expected.state.assignment().entries
        );
        assert_eq!(
            repeated.diagnostics.job_order,
            expected.diagnostics.job_order
        );
        let returned = crate::solve(&instance, 0.0, seed)?;
        assert_eq!(returned.entries, expected.state.assignment().entries);
    }
    Ok(())
}

fn objective_costs(instance: &Instance) -> HashMap<u64, f64> {
    instance
        .objective()
        .linear_terms()
        .map(|(id, c)| (id.into_inner(), c.into_inner()))
        .collect()
}
fn empty_state(instance: &Instance, lifted: &LiftedModel<'_>) -> HeuristicState {
    HeuristicState {
        selected: lifted.jobs().keys().map(|&j| (j, None)).collect(),
        values: State::from(
            instance
                .decision_variables()
                .keys()
                .map(|id| (id.into_inner(), 0.0))
                .collect::<HashMap<_, _>>(),
        ),
        objective: instance.objective().constant_term(),
        activities: vec![0.0; lifted.structure().rows.len()],
    }
}
fn named(mut constraint: Constraint, name: &str, subscripts: &[i64]) -> Constraint {
    constraint.name = Some(name.to_string());
    constraint.subscripts = subscripts.to_vec();
    constraint
}

// Preparation borrows ownership, effective domains and effects from the new lift.
// Duplicate forbidding rows forbid one start once, with both sources preserved.
#[test]
fn preparation_borrows_semantic_objects_and_keeps_forbidden_provenance() -> Result<()> {
    let instance = two_jobs(
        vec![
            row(30, true, &[(17, 2.0)], 0.0),
            row(40, false, &[(17, 3.0)], 0.0),
        ],
        &[(17, -100.0)],
    );
    let structure = classify(&instance)?;
    let lifted = LiftedModel::build(&instance, &structure, None);
    let jobs = prepare_jobs(
        &lifted,
        &objective_costs(&instance),
        1.0,
        &row_rules(&lifted),
    )?;
    let job = jobs.iter().find(|j| j.choice.job == 2).unwrap();
    assert!(std::ptr::eq(
        job.owner,
        lifted.choice_group_for_job(2).unwrap()
    ));
    assert!(std::ptr::eq(job.domain, lifted.job_domain(2).unwrap()));
    assert_eq!(job.choice.candidates.len(), 2); // Bounds-only compatibility view.
    assert_eq!(job.candidates.len(), 1); // Actual effective domain.
    assert_eq!(job.owner.variable_ids, vec![17, 901]);
    assert_eq!(job.candidates[0].start.variable_id, 901);
    assert!(std::ptr::eq(
        job.candidates[0].effects,
        lifted.candidate_effects(901).unwrap()
    ));
    assert_eq!(lifted.forbidden_start(17).unwrap().source_rows, vec![2, 3]);
    let result = construct(&instance, &lifted)?;
    assert_eq!(result.diagnostics.fixed_zero_candidates_excluded, 1);
    assert_eq!(result.state.assignment().entries[&17], 0.0);
    Ok(())
}

// One row has conflict + capacity + named resource views. It is scored and
// updated once, with its actual scale (3), never charged once per annotation.
#[test]
fn overlapping_views_share_one_activity_and_one_penalty() -> Result<()> {
    let instance = two_jobs(
        vec![named(
            row(30, false, &[(17, 3.0), (33, 3.0)], 3.0),
            "line_capacity",
            &[4, 0],
        )],
        &[],
    );
    let structure = classify(&instance)?;
    let lifted = LiftedModel::build(&instance, &structure, None);
    let rules = row_rules(&lifted);
    assert!(lifted.conflict_group(2).is_some());
    assert!(lifted.capacity_view(2).is_some());
    assert!(lifted.resource_slot(2).is_some());
    let jobs = prepare_jobs(&lifted, &objective_costs(&instance), 1.0, &rules)?;
    let first = jobs.iter().find(|j| j.choice.job == 2).unwrap();
    let c1 = first
        .candidates
        .iter()
        .find(|c| c.start.variable_id == 17)
        .unwrap();
    let second = jobs.iter().find(|j| j.choice.job == 8).unwrap();
    let c2 = second
        .candidates
        .iter()
        .find(|c| c.start.variable_id == 33)
        .unwrap();
    let mut state = empty_state(&instance, &lifted);
    let before = score(&state, c1, &rules)?;
    assert_eq!(before.resource_pressure, 1.0);
    state.select(first, c1)?;
    assert_eq!(state.row_activities()[2], 3.0);
    assert_eq!(state.conflict_occupancy(&lifted, 2), Some(1.0));
    let after = score(&state, c2, &rules)?;
    assert_eq!(after.violation_delta, 1.0);
    assert_eq!(after.resource_pressure, 3.0);
    state.select(second, c2)?;
    assert_eq!(state.row_violation(&structure, 2), 3.0);
    assert_eq!(state.conflict_occupancy(&lifted, 2), Some(2.0));
    Ok(())
}

// Only when violation and cost+pressure tie, avoid consuming more future starts.
#[test]
fn semantic_tie_break_preserves_more_future_start_options() -> Result<()> {
    let instance = model(
        variables(&[
            (10, 1, 0),
            (20, 1, 1),
            (30, 2, 0),
            (40, 2, 1),
            (50, 3, 0),
            (60, 3, 1),
        ]),
        vec![
            row(1, true, &[(10, 1.0), (20, 1.0)], 1.0),
            row(2, true, &[(30, 1.0), (40, 1.0)], 1.0),
            row(3, true, &[(50, 1.0), (60, 1.0)], 1.0),
            row(100, false, &[(10, 1.0), (30, 1.0), (50, 1.0)], 1.0),
            row(110, false, &[(20, 1.0), (40, 1.0)], 1.0),
        ],
        &[],
        0.0,
        Sense::Minimize,
    );
    let result = run(&instance)?;
    assert_eq!(result.diagnostics.job_order, vec![1, 2, 3]);
    assert_eq!(chosen(&result, 1), 20); // Blocks one future option instead of two.
    assert!(result.diagnostics.initially_feasible);
    Ok(())
}

// Count peer starts once across overlapping groups. Ignore same-job alternatives,
// forbidden starts, already blocked starts and jobs that have already been chosen.
#[test]
fn conflict_tie_break_counts_only_distinct_new_losses_of_unassigned_jobs() -> Result<()> {
    let instance = model(
        variables(&[
            (10, 1, 0),
            (20, 1, 1),
            (30, 2, 0),
            (40, 2, 1),
            (50, 2, 2),
            (60, 3, 0),
        ]),
        vec![
            row(1, true, &[(10, 1.0), (20, 1.0)], 1.0),
            row(2, true, &[(30, 1.0), (40, 1.0), (50, 1.0)], 1.0),
            row(3, true, &[(60, 1.0)], 1.0),
            row(4, true, &[(40, 1.0)], 0.0),
            row(
                100,
                false,
                &[(10, 1.0), (20, 1.0), (30, 1.0), (40, 1.0)],
                1.0,
            ),
            row(110, false, &[(10, 1.0), (30, 1.0), (50, 1.0)], 1.0),
            row(120, false, &[(50, 1.0), (60, 1.0)], 1.0),
        ],
        &[],
        0.0,
        Sense::Minimize,
    );
    let structure = classify(&instance)?;
    let lifted = LiftedModel::build(&instance, &structure, None);
    let jobs = prepare_jobs(
        &lifted,
        &objective_costs(&instance),
        1.0,
        &row_rules(&lifted),
    )?;
    let owners: HashMap<_, _> = jobs
        .iter()
        .flat_map(|j| {
            j.domain
                .effective_available
                .iter()
                .map(move |c| (c.variable_id, j.choice.job))
        })
        .collect();
    let mut state = empty_state(&instance, &lifted);
    let third = jobs.iter().find(|j| j.choice.job == 3).unwrap();
    state.select(third, &third.candidates[0])?; // Blocks 50, which should not count again.
    let first = jobs.iter().find(|j| j.choice.job == 1).unwrap();
    let c = first
        .candidates
        .iter()
        .find(|c| c.start.variable_id == 10)
        .unwrap();
    assert_eq!(future_conflict_loss(&state, &lifted, c, &owners), 1); // Only 30.
    let second = jobs.iter().find(|j| j.choice.job == 2).unwrap();
    let chosen = second
        .candidates
        .iter()
        .find(|c| c.start.variable_id == 30)
        .unwrap();
    state.select(second, chosen)?;
    assert_eq!(future_conflict_loss(&state, &lifted, c, &owners), 0);
    Ok(())
}

fn stock_model(forced: bool) -> Result<Instance> {
    let mut vars = variables(&[(10, 1, 0), (20, 1, 1), (30, 2, 0), (40, 2, 1)]);
    if forced {
        fix(&mut vars, 10, 1.0)?;
        fix(&mut vars, 30, 1.0)?;
    }
    Ok(model(
        vars,
        vec![
            row(1, true, &[(10, 1.0), (20, 1.0)], 1.0),
            row(2, true, &[(30, 1.0), (40, 1.0)], 1.0),
            named(
                row(100, false, &[(10, 2.0), (30, 3.0)], 4.0),
                "cumulative_parts_stock",
                &[7, 0],
            ),
            named(
                row(
                    110,
                    false,
                    &[(10, 9.0), (20, 9.0), (30, 1.0), (40, 1.0)],
                    12.0,
                ),
                "cumulative_parts_stock",
                &[7, 1],
            ),
            named(
                row(
                    120,
                    false,
                    &[(10, 9.0), (20, 9.0), (30, 1.0), (40, 1.0)],
                    10.0,
                ),
                "cumulative_parts_stock",
                &[7, 1],
            ),
        ],
        &[],
        0.0,
        Sense::Minimize,
    ))
}

// Different weights across checkpoints and duplicate checkpoint times are legal
// views, so use each cached row effect rather than an invented uniform prefix.
#[test]
fn cumulative_scoring_uses_each_actual_checkpoint_without_profile_assumptions() -> Result<()> {
    let instance = stock_model(false)?;
    let structure = classify(&instance)?;
    let lifted = LiftedModel::build(&instance, &structure, None);
    assert_eq!(
        lifted.cumulative_resource(7).unwrap().checkpoint_rows,
        vec![2, 3, 4]
    );
    let rules = row_rules(&lifted);
    let jobs = prepare_jobs(&lifted, &objective_costs(&instance), 1.0, &rules)?;
    let job = jobs.iter().find(|j| j.choice.job == 1).unwrap();
    let c = job
        .candidates
        .iter()
        .find(|c| c.start.variable_id == 10)
        .unwrap();
    let state = empty_state(&instance, &lifted);
    assert_eq!(c.effects.effect_on_row(2), Some(2.0));
    assert_eq!(c.effects.effect_on_row(3), Some(9.0));
    assert_eq!(c.effects.effect_on_row(4), Some(9.0));
    let actual = score(&state, c, &rules)?;
    assert!((actual.resource_pressure - (4.0 / 16.0 + 81.0 / 144.0 + 81.0 / 100.0)).abs() < 1e-12);
    Ok(())
}

// Repair can inspect the affected part, checkpoint, original constraint and slack.
#[test]
fn cumulative_bottleneck_diagnostics_retain_part_time_and_original_row() -> Result<()> {
    let instance = stock_model(true)?;
    let result = run(&instance)?;
    assert!(!result.diagnostics.initially_feasible);
    assert_eq!(result.diagnostics.violated_rows.len(), 1);
    let row = &result.diagnostics.violated_rows[0];
    assert_eq!(row.constraint_id, 100);
    assert_eq!(row.activity, 5.0);
    assert_eq!(row.violation, 1.0);
    let checkpoint = row.cumulative_checkpoint.unwrap();
    assert_eq!((checkpoint.part, checkpoint.through_time), (7, 0));
    let bottleneck = &result.diagnostics.cumulative_bottlenecks[0];
    assert_eq!(bottleneck.constraint_id, 100);
    assert_eq!(bottleneck.slack, -1.0);
    assert_eq!(bottleneck.normalized_slack, -0.25);
    assert_eq!(bottleneck.violated_checkpoints, 1);
    Ok(())
}

// A bounds-forced start forbidden by a row gives an EMPTY effective domain. The
// constructor must not fall back to the bounds-only JobChoice compatibility view.
#[test]
fn forbidden_forced_start_is_not_resurrected_from_bounds_only_candidates() -> Result<()> {
    let mut vars = variables(&[(10, 1, 0), (20, 1, 1)]);
    fix(&mut vars, 10, 1.0)?;
    let instance = model(
        vars,
        vec![
            row(1, true, &[(10, 1.0), (20, 1.0)], 1.0),
            row(2, true, &[(10, 1.0)], 0.0),
        ],
        &[],
        0.0,
        Sense::Minimize,
    );
    let structure = classify(&instance)?;
    let lifted = LiftedModel::build(&instance, &structure, None);
    assert!(lifted.job(1).unwrap().forced_candidate().is_some());
    assert!(lifted.job_domain(1).unwrap().is_empty());
    let result = construct(&instance, &lifted)?;
    assert_eq!(result.diagnostics.unassigned_jobs, vec![1]);
    assert_eq!(result.state.assignment().entries[&10], 0.0);
    assert!(!result.diagnostics.bounds_feasible);
    assert!(result.feasible_incumbent().is_none());
    Ok(())
}

// Generic ChoiceGroups have ownership but are not new scheduling decisions in
// this migration. Their unlifted defaults, including original fixed ones, remain.
#[test]
fn generic_choice_group_ownership_is_not_confused_with_scheduled_jobs() -> Result<()> {
    let mut vars = variables(&[(10, 1, 0), (20, 1, 1)]);
    vars.insert(90.into(), DecisionVariable::binary(90.into()));
    vars.insert(91.into(), DecisionVariable::binary(91.into()));
    fix(&mut vars, 90, 1.0)?;
    let instance = model(
        vars,
        vec![
            row(1, true, &[(10, 1.0), (20, 1.0)], 1.0),
            row(2, true, &[(90, 1.0), (91, 1.0)], 1.0),
        ],
        &[],
        0.0,
        Sense::Minimize,
    );
    let result = run(&instance)?;
    assert_eq!(result.diagnostics.jobs_total, 1);
    assert_eq!(result.diagnostics.generic_choice_groups, 1);
    assert_eq!(result.diagnostics.unlifted_variables, 2);
    assert_eq!(result.state.assignment().entries[&90], 1.0);
    assert_eq!(result.state.assignment().entries[&91], 0.0);
    assert!(result.diagnostics.initially_feasible);
    Ok(())
}
