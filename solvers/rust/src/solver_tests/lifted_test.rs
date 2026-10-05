use super::*;
use crate::classify::classify;
use anyhow::Result;
use ommx::{ATol, Bound, Constraint, DecisionVariable, Evaluate, Function, Sense, coeff, linear};

fn row(id: u64, equal: bool, terms: &[(u64, f64)], rhs: f64) -> Constraint {
    let mut function = Function::Zero;
    if rhs != 0.0 {
        function += Function::from(coeff!(-rhs));
    }
    for &(variable, coefficient) in terms {
        function += Function::from(coeff!(coefficient) * linear!(variable));
    }
    if equal {
        Constraint::equal_to_zero(id.into(), function)
    } else {
        Constraint::less_than_or_equal_to_zero(id.into(), function)
    }
}

fn variables(starts: &[(u64, i64, i64)]) -> BTreeMap<VariableID, DecisionVariable> {
    starts
        .iter()
        .map(|&(id, job, time)| {
            let mut variable = DecisionVariable::binary(id.into());
            variable.metadata.name = Some("x".into());
            variable.metadata.subscripts = vec![job, time];
            (id.into(), variable)
        })
        .collect()
}

fn model(variables: BTreeMap<VariableID, DecisionVariable>, rows: Vec<Constraint>) -> Instance {
    Instance::new(
        Sense::Minimize,
        Function::Zero,
        variables,
        rows.into_iter()
            .map(|constraint| (constraint.id, constraint))
            .collect(),
    )
    .unwrap()
}

fn starts() -> BTreeMap<VariableID, DecisionVariable> {
    // Deliberately sparse IDs, in a different order from time.
    variables(&[(17, 2, 7), (105, 2, 1), (9001, 2, 4)])
}

fn assignment() -> Constraint {
    let mut constraint = row(90, true, &[(17, 2.0), (105, 2.0), (9001, 2.0)], 2.0);
    constraint.name = Some("one_start_per_order".into());
    constraint.subscripts = vec![2];
    constraint
}

#[test]
fn validated_assignment_lifts_one_job_with_original_ids_and_sorted_times() -> Result<()> {
    let mut vars = starts();
    vars.insert(80000.into(), DecisionVariable::binary(80000.into()));
    let instance = model(vars, vec![assignment()]);
    let structure = classify(&instance)?;
    let view = LiftedModel::build(&instance, &structure, None);
    assert_eq!(view.jobs().len(), 1);
    assert!(view.skipped_groups().is_empty());
    let job = view.job(2).unwrap();
    assert_eq!(job.job, 2);
    assert_eq!(structure.rows[job.assignment_row].constraint_id, 90);
    assert_eq!(job.variable_ids, vec![17, 105, 9001]);
    assert_eq!(
        job.candidates,
        vec![
            StartCandidate {
                time: 1,
                variable_id: 105
            },
            StartCandidate {
                time: 4,
                variable_id: 9001
            },
            StartCandidate {
                time: 7,
                variable_id: 17
            },
        ]
    );
    assert_eq!(job.candidate(4).unwrap().variable_id, 9001);
    assert!(job.forced_candidate().is_none());
    assert_eq!(view.unlifted_variables(), &[80000]);
    assert!(view.job(999).is_none());
    Ok(())
}

#[test]
fn structural_fallback_lifts_without_trusting_a_rejected_name() -> Result<()> {
    let mut constraint = assignment();
    constraint.subscripts = vec![123]; // Wrong supplied job: classifier rejects it.
    let instance = model(starts(), vec![constraint]);
    let structure = classify(&instance)?;
    assert_eq!(
        structure.rows[0].classification.evidence,
        Evidence::StructuralFallback
    );
    assert!(
        structure.rows[0]
            .classification
            .metadata_rejection
            .is_some()
    );
    let view = LiftedModel::build(&instance, &structure, None);
    assert!(view.job(2).is_some());
    assert!(view.job(123).is_none());
    Ok(())
}

#[test]
fn original_and_current_bounds_exclude_zero_choices_without_losing_ownership() -> Result<()> {
    let mut vars = starts();
    let fixed = vars
        .remove(&17.into())
        .unwrap()
        .with_bound(Bound::new(0.0, 0.0)?, ATol::default())?;
    vars.insert(17.into(), fixed);
    let instance = model(vars, vec![assignment()]);
    let structure = classify(&instance)?;
    let current = Bounds::from([(17, (0.0, 1.0)), (105, (0.0, 0.0))]);
    let view = LiftedModel::build(&instance, &structure, Some(&current));
    let job = view.job(2).unwrap();
    assert_eq!(
        job.forced_candidate(),
        Some(&StartCandidate {
            time: 4,
            variable_id: 9001
        })
    );
    assert_eq!(job.variable_ids, vec![17, 105, 9001]);
    assert!(view.unlifted_variables().is_empty());
    assert!(view.affected_rows(2, 7).is_none());
    // Wider current bounds cannot revive an original fixed-zero variable.
    assert_eq!(
        instance.decision_variables()[&17.into()].bound().upper(),
        0.0
    );
    assert_eq!(structure.rows[0].terms.len(), 3);
    Ok(())
}

#[test]
fn forced_one_keeps_only_that_candidate_for_original_or_supplied_bounds() -> Result<()> {
    for supplied in [false, true] {
        let mut vars = starts();
        if !supplied {
            let fixed = vars
                .remove(&105.into())
                .unwrap()
                .with_bound(Bound::new(1.0, 1.0)?, ATol::default())?;
            vars.insert(105.into(), fixed);
        }
        let instance = model(vars, vec![assignment()]);
        let structure = classify(&instance)?;
        let current = Bounds::from([(105, (1.0, 1.0))]);
        let view = LiftedModel::build(&instance, &structure, supplied.then_some(&current));
        let job = view.job(2).unwrap();
        assert_eq!(job.candidates.len(), 1);
        assert_eq!(job.forced_candidate().unwrap().variable_id, 105);
        assert_eq!(job.variable_ids.len(), 3);
    }
    Ok(())
}

#[test]
fn exact_binary_intersection_does_not_snap_near_bounds() -> Result<()> {
    let instance = model(starts(), vec![assignment()]);
    let structure = classify(&instance)?;
    let current = Bounds::from([(17, (0.0, 1.0 - 1e-12)), (105, (1e-12, 1.0))]);
    let view = LiftedModel::build(&instance, &structure, Some(&current));
    assert_eq!(
        view.job(2).unwrap().forced_candidate().unwrap().variable_id,
        105
    );
    Ok(())
}

#[test]
fn inconsistent_domains_skip_the_whole_group_with_a_reason() -> Result<()> {
    let instance = model(starts(), vec![assignment()]);
    let structure = classify(&instance)?;
    for (bounds, reason) in [
        (
            Bounds::from([(17, (f64::NAN, 1.0))]),
            SkipReason::InvalidBounds,
        ),
        (Bounds::from([(17, (1.0, 0.0))]), SkipReason::InvalidBounds),
        (
            Bounds::from([(17, (1e-12, 1.0 - 1e-12))]),
            SkipReason::EmptyBinaryDomain,
        ),
        (
            Bounds::from([(17, (1.0, 1.0)), (105, (1.0, 1.0))]),
            SkipReason::MultipleForcedCandidates,
        ),
        (
            Bounds::from([(17, (0.0, 0.0)), (105, (0.0, 0.0)), (9001, (0.0, 0.0))]),
            SkipReason::NoAvailableCandidate,
        ),
    ] {
        let view = LiftedModel::build(&instance, &structure, Some(&bounds));
        assert!(view.jobs().is_empty());
        assert_eq!(
            view.skipped_groups(),
            &[SkippedGroup {
                assignment_row: 0,
                reason
            }]
        );
        assert_eq!(view.unlifted_variables(), &[17, 105, 9001]);
    }
    Ok(())
}

#[test]
fn incomplete_mixed_anonymous_and_duplicate_metadata_groups_stay_unlifted() -> Result<()> {
    let mut anonymous = starts();
    for variable in anonymous.values_mut() {
        variable.metadata.name = None;
        variable.metadata.subscripts.clear();
    }
    let mut mixed = starts();
    mixed.get_mut(&9001.into()).unwrap().metadata.subscripts = vec![8, 4];
    let mut duplicate = starts();
    duplicate.get_mut(&9001.into()).unwrap().metadata.subscripts = vec![2, 1];
    let instances = [
        model(starts(), vec![row(90, true, &[(17, 1.0), (105, 1.0)], 1.0)]),
        model(mixed, vec![assignment()]),
        model(anonymous, vec![assignment()]),
        model(duplicate, vec![assignment()]),
    ];
    for instance in instances {
        let structure = classify(&instance)?;
        let view = LiftedModel::build(&instance, &structure, None);
        assert!(view.jobs().is_empty());
        assert_eq!(
            view.skipped_groups()[0].reason,
            SkipReason::NoValidatedJobAssignment
        );
        assert_eq!(view.unlifted_variables().len(), 3);
    }
    Ok(())
}

#[test]
fn defensive_checks_reject_inconsistent_job_mapping_and_nonbinary_domains() -> Result<()> {
    let instance = model(starts(), vec![assignment()]);
    for corruption in 0..3 {
        let mut structure = classify(&instance)?;
        match corruption {
            0 => {
                structure.job_starts.remove(&9001);
            }
            1 => {
                structure.job_starts.get_mut(&9001).unwrap().time = 1;
            }
            _ => {
                structure.rows[0].classification.kind = ConstraintKind::Assignment { job: Some(8) };
            }
        }
        let view = LiftedModel::build(&instance, &structure, None);
        assert!(view.jobs().is_empty());
    }
    // A stale classifier is outside the API contract, but binary kind is still
    // checked against the authoritative Instance before accepting ownership.
    let structure = classify(&instance)?;
    let mut vars = starts();
    vars.insert(17.into(), DecisionVariable::continuous(17.into()));
    let changed = model(vars, vec![assignment()]);
    let view = LiftedModel::build(&changed, &structure, None);
    assert_eq!(
        view.skipped_groups()[0].reason,
        SkipReason::NonBinaryVariable
    );
    Ok(())
}

#[test]
fn overlaps_are_rejected_before_filtering_and_do_not_disable_unrelated_jobs() -> Result<()> {
    let mut vars = starts();
    vars.extend(variables(&[(999, 8, 1), (2001, 8, 5)]));
    let instance = model(
        vars,
        vec![
            assignment(),
            row(95, true, &[(17, 1.0), (105, 1.0)], 1.0), // Partial, anonymous owner.
            row(100, true, &[(999, 1.0), (2001, 1.0)], 1.0),
        ],
    );
    let structure = classify(&instance)?;
    assert!(!structure.exactly_one_groups_disjoint);
    let bounds = Bounds::from([(17, (0.0, 0.0)), (105, (0.0, 0.0))]);
    let view = LiftedModel::build(&instance, &structure, Some(&bounds));
    assert!(view.job(2).is_none());
    assert!(view.job(8).is_some());
    assert_eq!(
        view.skipped_groups()[0].reason,
        SkipReason::OverlappingOwnership
    );
    assert_eq!(view.unlifted_variables(), &[17, 105, 9001]);
    Ok(())
}

#[test]
fn duplicate_owning_rows_reject_both_instead_of_silently_selecting_one() -> Result<()> {
    let instance = model(
        starts(),
        vec![
            assignment(),
            row(190, true, &[(17, 1.0), (105, 1.0), (9001, 1.0)], 1.0),
        ],
    );
    let structure = classify(&instance)?;
    let view = LiftedModel::build(&instance, &structure, None);
    assert!(view.jobs().is_empty());
    assert_eq!(view.skipped_groups().len(), 2);
    assert!(
        view.skipped_groups()
            .iter()
            .all(|g| g.reason == SkipReason::OverlappingOwnership)
    );
    Ok(())
}

#[test]
fn effects_borrow_classifier_incidence_and_moves_visit_the_sparse_union() -> Result<()> {
    let instance = model(
        starts(),
        vec![
            assignment(),
            row(200, false, &[(17, 3.0)], 7.0),
            row(500, false, &[(105, -2.0), (9001, 1.0)], 0.0), // Generic, mixed signs.
            row(700, false, &[(17, 1.0), (105, 2.0)], 2.0),
        ],
    );
    let structure = classify(&instance)?;
    let view = LiftedModel::build(&instance, &structure, None);
    assert!(std::ptr::eq(view.structure(), &structure));
    for candidate in &view.job(2).unwrap().candidates {
        let actual = view.affected_rows(2, candidate.time).unwrap();
        let expected = structure.variable_rows[&candidate.variable_id].as_slice();
        assert_eq!(actual, expected);
        assert!(std::ptr::eq(actual, expected)); // No duplicated incidence table.
    }
    assert_eq!(view.affected_rows_for_move(2, 7, 1), Some(vec![0, 1, 2, 3]));
    assert_eq!(view.affected_rows_for_move(2, 1, 7), Some(vec![0, 1, 2, 3]));
    assert_eq!(view.affected_rows_for_move(2, 1, 1), Some(vec![]));
    assert_eq!(view.affected_rows_for_move(2, 1, 99), None);
    assert_eq!(view.affected_rows_for_move(99, 1, 7), None);
    Ok(())
}

#[test]
fn row_fixings_are_not_implicitly_propagated_and_model_remains_authoritative() -> Result<()> {
    let instance = model(
        starts(),
        vec![assignment(), row(190, true, &[(17, 1.0)], 0.0)],
    );
    let structure = classify(&instance)?;
    let view = LiftedModel::build(&instance, &structure, None);
    assert_eq!(view.job(2).unwrap().candidates.len(), 3);
    // A candidate can violate a separate constraint. The eventual heuristic
    // must still check/repair it, or receive this fixing through current_bounds.
    assert!(view.affected_rows(2, 7).unwrap().contains(&1));
    let bounds = Bounds::from([(17, (0.0, 0.0))]);
    let tightened = LiftedModel::build(&instance, &structure, Some(&bounds));
    assert_eq!(tightened.job(2).unwrap().candidates.len(), 2);
    assert_eq!(view.job(2).unwrap().candidates.len(), 3); // Separate snapshots.
    assert_eq!(instance.constraints().len(), 2);
    Ok(())
}

#[test]
fn tiny_one_hot_domains_match_exhaustive_binary_feasibility() -> Result<()> {
    let instance = model(starts(), vec![assignment()]);
    let structure = classify(&instance)?;
    let ids = [17, 105, 9001];
    let domains = [(0.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
    // All 27 domain combinations, checked against the original OMMX equality.
    for code in 0..27 {
        let mut digits = code;
        let bounds: Bounds = ids
            .iter()
            .map(|&id| {
                let bound = domains[digits % 3];
                digits /= 3;
                (id, bound)
            })
            .collect();
        let mut feasible_ids = Vec::new();
        for mask in 0..8 {
            let values: HashMap<_, _> = ids
                .iter()
                .enumerate()
                .map(|(i, &id)| (id, ((mask >> i) & 1) as f64))
                .collect();
            let within_bounds = ids.iter().all(|id| {
                let (lo, hi) = bounds[id];
                lo <= values[id] && values[id] <= hi
            });
            let evaluated =
                instance.evaluate(&ommx::v1::State::from(values.clone()), ATol::default())?;
            if within_bounds && evaluated.feasible() {
                feasible_ids.push(*ids.iter().find(|&&id| values[&id] == 1.0).unwrap());
            }
        }
        feasible_ids.sort_unstable();
        let view = LiftedModel::build(&instance, &structure, Some(&bounds));
        let mut represented: Vec<_> = view
            .job(2)
            .into_iter()
            .flat_map(|job| job.candidates.iter().map(|candidate| candidate.variable_id))
            .collect();
        represented.sort_unstable();
        assert_eq!(represented, feasible_ids, "domain combination {code}");
    }
    Ok(())
}

// Small regressions for the relationships between the added semantic views.
#[cfg(test)]
mod semantic_view_tests {
    use super::*;
    use crate::classify::classify;
    use ommx::{Constraint, DecisionVariable, Function, Sense, coeff, linear};

    fn row(
        id: u64,
        equal: bool,
        terms: &[(u64, f64)],
        rhs: f64,
        name: Option<&str>,
        subscripts: &[i64],
    ) -> Constraint {
        let mut function = Function::Zero;
        if rhs != 0.0 {
            function += Function::from(coeff!(-rhs));
        }
        for &(variable_id, coefficient) in terms {
            function += Function::from(coeff!(coefficient) * linear!(variable_id));
        }
        let mut constraint = if equal {
            Constraint::equal_to_zero(id.into(), function)
        } else {
            Constraint::less_than_or_equal_to_zero(id.into(), function)
        };
        constraint.name = name.map(str::to_owned);
        constraint.subscripts = subscripts.to_vec();
        constraint
    }

    fn fixture() -> Instance {
        let mut variables = BTreeMap::new();
        for (id, job, time) in [(17_u64, 2, 0), (105, 2, 1), (999, 8, 0)] {
            let mut variable = DecisionVariable::binary(id.into());
            variable.metadata.name = Some("x".into());
            variable.metadata.subscripts = vec![job, time];
            variables.insert(id.into(), variable);
        }
        for id in [2001_u64, 3001, 9001] {
            variables.insert(id.into(), DecisionVariable::binary(id.into()));
        }
        let rows = vec![
            row(10, true, &[(17, -2.0), (105, -2.0)], -2.0, None, &[]),
            row(20, true, &[(2001, 1.0), (3001, 1.0)], 1.0, None, &[]),
            row(
                30,
                false,
                &[(17, 3.0), (999, 3.0)],
                3.0,
                Some("line_capacity"),
                &[4, 0],
            ),
            row(40, false, &[(17, 1.0), (2001, 1.0)], 1.0, None, &[]),
            row(
                50,
                false,
                &[(17, 2.0)],
                0.0,
                Some("regional_outage"),
                &[3, 0],
            ),
            row(
                60,
                false,
                &[(17, 2.0)],
                0.0,
                Some("cumulative_parts_stock"),
                &[7, 0],
            ),
            // Different per-job weights across checkpoints are allowed. These
            // are separate rows, not an implicitly certified cumulative profile.
            row(
                70,
                false,
                &[(17, 9.0), (105, 9.0)],
                12.0,
                Some("cumulative_parts_stock"),
                &[7, 1],
            ),
            row(80, false, &[(105, -2.0), (3001, 1.0)], 0.0, None, &[]),
        ];
        Instance::new(
            Sense::Minimize,
            Function::Zero,
            variables,
            rows.into_iter()
                .map(|constraint| (constraint.id, constraint))
                .collect(),
        )
        .unwrap()
    }

    #[test]
    fn zero_capacity_views_remain_reachable_through_reverse_indexes() {
        let instance = fixture();
        let structure = classify(&instance).unwrap();
        let view = LiftedModel::build(&instance, &structure, None);
        let forbidden = view.forbidden_start(17).unwrap();
        assert_eq!(forbidden.source_rows, vec![4, 5]);
        assert_eq!(
            view.resource_slots_for_variable(17)
                .map(|slot| slot.row_index)
                .collect::<Vec<_>>(),
            vec![2, 4]
        );
        assert_eq!(
            view.cumulative_checkpoints_for_variable(17)
                .map(|checkpoint| checkpoint.row_index)
                .collect::<Vec<_>>(),
            vec![5, 6]
        );
        for &row_index in view
            .resource_slots()
            .keys()
            .chain(view.cumulative_checkpoints().keys())
        {
            assert!(view.capacity_view(row_index).is_some());
            for &(variable_id, _) in &structure.rows[row_index].terms {
                assert!(
                    view.capacity_row_ids_for_variable(variable_id)
                        .contains(&row_index)
                );
            }
        }
        assert_eq!(
            view.cumulative_resource(7).unwrap().checkpoint_rows,
            vec![5, 6]
        );
    }

    #[test]
    fn resource_annotations_consume_classifier_results_without_reparsing_labels() {
        let instance = fixture();
        let mut structure = classify(&instance).unwrap();
        // Simulate stripping display labels after classification. Typed semantic
        // results still carry all information required by the view builders.
        for row in &mut structure.rows {
            row.name = None;
            row.subscripts.clear();
        }
        let view = LiftedModel::build(&instance, &structure, None);
        let slot = view.resource_slot(4).unwrap();
        assert_eq!(slot.kind, ResourceKind::RegionalOutage);
        assert_eq!(slot.resource_ids, vec![3]);
        assert_eq!(view.cumulative_checkpoint(5).unwrap().part, 7);
        // Typed kind alone is insufficient without the required named evidence.
        structure.rows[4].classification.evidence = Evidence::Unknown;
        structure.rows[5].classification.evidence = Evidence::Unknown;
        let view = LiftedModel::build(&instance, &structure, None);
        assert!(view.resource_slot(4).is_none());
        assert!(view.cumulative_checkpoint(5).is_none());
    }

    #[test]
    fn semantic_views_share_ownership_and_keep_empty_effective_domains_explicit() {
        let instance = fixture();
        let structure = classify(&instance).unwrap();
        let bounds = Bounds::from([(17, (1.0, 1.0))]);
        let view = LiftedModel::build(&instance, &structure, Some(&bounds));
        assert_eq!(view.variable_owner(17), Some(0));
        assert_eq!(view.choice_group_for_job(2).unwrap().row_index, 0);
        assert_eq!(view.job_domain(2).unwrap().choice_group, 0);
        assert_eq!(
            view.job(2).unwrap().forced_candidate().unwrap().variable_id,
            17
        );
        assert!(view.effective_candidates(2).unwrap().is_empty());
        assert!(view.effective_candidates(9999).is_none());
        assert_eq!(
            view.empty_job_domains()
                .map(|domain| domain.job)
                .collect::<Vec<_>>(),
            vec![2]
        );
        // Generic choice ownership is retained without pretending it is a job.
        assert_eq!(view.variable_owner(2001), Some(1));
        assert!(view.unlifted_variables().contains(&2001));
        assert!(!view.unowned_variables().contains(&2001));
        // Multiple overlapping conflicts do not acquire ownership of a decision.
        assert_eq!(view.conflict_group_ids_for_variable(17), &[2, 3]);
        assert_eq!(view.variable_owner(17), Some(0));
    }

    #[test]
    fn cached_effects_match_normalized_rows_and_include_isolated_variables() {
        let instance = fixture();
        let structure = classify(&instance).unwrap();
        let view = LiftedModel::build(&instance, &structure, None);
        for (&variable_id, expected_rows) in &structure.variable_rows {
            let effects = view.candidate_effects(variable_id).unwrap();
            assert_eq!(
                effects
                    .row_effects
                    .iter()
                    .map(|effect| effect.row_index)
                    .collect::<Vec<_>>(),
                *expected_rows
            );
            for effect in &effects.row_effects {
                let coefficient = structure.rows[effect.row_index]
                    .terms
                    .iter()
                    .find(|(id, _)| *id == variable_id)
                    .unwrap()
                    .1;
                assert_eq!(effects.effect_on_row(effect.row_index), Some(coefficient));
            }
        }
        assert_eq!(
            view.candidate_effects(17).unwrap().effect_on_row(0),
            Some(2.0)
        );
        assert_eq!(
            view.candidate_effects(105).unwrap().effect_on_row(7),
            Some(-2.0)
        );
        assert!(view.candidate_effects(9001).unwrap().row_effects.is_empty());
    }
}
