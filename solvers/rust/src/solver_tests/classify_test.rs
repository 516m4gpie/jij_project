use super::*;
use ommx::{ATol, Bound, Constraint, DecisionVariable, Function, Sense, coeff, linear};

fn row(id: u64, equal: bool, terms: &[(u64, f64)], rhs: f64) -> Constraint {
    let mut f = Function::Zero;
    if rhs != 0.0 {
        f += Function::from(coeff!(-rhs));
    }
    for &(variable, a) in terms {
        if a != 0.0 {
            f += Function::from(coeff!(a) * linear!(variable));
        }
    }
    if equal {
        Constraint::equal_to_zero(id.into(), f)
    } else {
        Constraint::less_than_or_equal_to_zero(id.into(), f)
    }
}

fn model(rows: Vec<Constraint>) -> Instance {
    Instance::new(
        Sense::Minimize,
        Function::from(coeff!(2.0) * linear!(17) + linear!(105)),
        [17_u64, 105, 999]
            .into_iter()
            .map(|id| (id.into(), DecisionVariable::binary(id.into())))
            .collect(),
        rows.into_iter().map(|c| (c.id, c)).collect(),
    )
    .unwrap()
}

#[test]
fn recognizes_initial_patterns_and_overlapping_tags() -> Result<()> {
    let instance = model(vec![
        row(2, true, &[(17, 1.0), (105, 1.0)], 1.0),
        row(10, false, &[(17, 3.0), (105, 2.0)], 4.0),
        row(90, true, &[(999, -2.0)], 0.0),
        row(120, false, &[(999, 1.0)], 0.0),
        row(777, false, &[(17, -1.0), (105, 1.0)], 0.0),
    ]);
    let s = classify(&instance)?;
    assert_eq!(s.rows.len(), 5);
    assert_eq!(s.count(ConstraintTag::FixedZero), 2);
    assert_eq!(s.count(ConstraintTag::ExactlyOne), 1);
    assert_eq!(s.count(ConstraintTag::WeightedCapacity), 2);
    assert_eq!(s.count(ConstraintTag::Generic), 1);
    assert_eq!(
        s.rows[3].tags,
        vec![ConstraintTag::FixedZero, ConstraintTag::WeightedCapacity]
    );
    assert_eq!(s.rows[4].constraint_id, 777);
    assert_eq!(s.variable_rows[&17], vec![0, 1, 4]);
    assert_eq!(s.exactly_one_rows, vec![0]);
    assert_eq!(s.exactly_one_variable_count(), 2);
    assert!(s.exactly_one_groups_disjoint);
    Ok(())
}

#[test]
fn scaled_equalities_work_but_almost_equal_is_not_exactly_one() -> Result<()> {
    let s = classify(&model(vec![
        row(0, true, &[(17, -2.0), (105, -2.0)], -2.0),
        row(1, true, &[(17, 1.0), (105, 1.0 + 1e-10)], 1.0),
        row(2, true, &[(17, 1.0), (105, 1.0)], 1.0 + 1e-10),
        row(3, true, &[(17, 1.0), (105, 1.0), (999, 1e-12)], 1.0),
        row(4, true, &[(999, 1.0)], 1.0),
    ]))?;
    assert_eq!(s.exactly_one_rows, vec![0, 4]);
    assert_eq!(s.rows[0].terms, vec![(17, 2.0), (105, 2.0)]);
    assert_eq!(s.rows[0].rhs, 2.0);
    assert_eq!(s.rows[3].terms.len(), 3);
    assert_eq!(s.count(ConstraintTag::Generic), 3);
    Ok(())
}

#[test]
fn never_flips_inequalities_or_turns_covering_into_capacity() -> Result<()> {
    let s = classify(&model(vec![
        row(0, false, &[(17, -1.0), (105, -1.0)], -1.0),
        row(1, false, &[(999, -1.0)], 0.0),
        row(2, false, &[(17, 1.0), (105, 1.0)], 1.0),
    ]))?;
    assert_eq!(s.rows[0].terms, vec![(17, -1.0), (105, -1.0)]);
    assert_eq!(s.rows[0].rhs, -1.0);
    assert_eq!(s.count(ConstraintTag::Generic), 2);
    assert_eq!(s.count(ConstraintTag::ExactlyOne), 0);
    assert_eq!(s.count(ConstraintTag::FixedZero), 0);
    assert_eq!(s.count(ConstraintTag::WeightedCapacity), 1);
    Ok(())
}

#[test]
fn respects_domains_instead_of_guessing_binary_or_nonnegative() -> Result<()> {
    let rows = vec![
        row(0, true, &[(17, 1.0), (105, 1.0)], 1.0),
        row(1, false, &[(17, 1.0)], 0.0),
        row(2, false, &[(105, 3.0)], 5.0),
    ];
    let instance = Instance::new(
        Sense::Minimize,
        Function::Zero,
        BTreeMap::from([
            (17.into(), DecisionVariable::continuous(17.into())),
            (
                105.into(),
                DecisionVariable::integer(105.into())
                    .with_bound(Bound::new(0.0, 3.0)?, ATol::default())?,
            ),
        ]),
        rows.into_iter().map(|c| (c.id, c)).collect(),
    )?;
    let s = classify(&instance)?;
    assert_eq!(s.count(ConstraintTag::ExactlyOne), 0);
    assert_eq!(s.count(ConstraintTag::FixedZero), 0);
    assert_eq!(s.rows[2].tags, vec![ConstraintTag::WeightedCapacity]);
    Ok(())
}

#[test]
fn combines_duplicates_preserves_constants_and_isolated_variables() -> Result<()> {
    let s = classify(&model(vec![
        row(40, true, &[(17, 0.5), (17, 0.5), (105, 1.0)], 1.0),
        row(41, false, &[(17, 2.0), (17, -2.0)], -1.0),
        row(42, true, &[], 0.0),
    ]))?;
    assert_eq!(s.rows[0].terms, vec![(17, 1.0), (105, 1.0)]);
    assert!(s.rows[0].has(ConstraintTag::ExactlyOne));
    assert!(s.rows[1].terms.is_empty());
    assert_eq!(s.rows[1].rhs, -1.0); // Infeasible constant row is retained.
    assert_eq!(s.rows[1].tags, vec![ConstraintTag::Generic]);
    assert_eq!(s.rows[2].tags, vec![ConstraintTag::Generic]);
    assert!(s.variable_rows[&999].is_empty());
    Ok(())
}

#[test]
fn overlapping_groups_are_detected_without_discarding_either_row() -> Result<()> {
    let s = classify(&model(vec![
        row(5, true, &[(17, 1.0), (105, 1.0)], 1.0),
        row(8, true, &[(105, 1.0), (999, 1.0)], 1.0),
    ]))?;
    assert!(!s.exactly_one_groups_disjoint);
    assert_eq!(s.exactly_one_rows, vec![0, 1]);
    assert_eq!(s.exactly_one_variable_count(), 3);
    assert_eq!(s.variable_rows[&105], vec![0, 1]);
    Ok(())
}

#[test]
fn rejects_nonlinear_rows_instead_of_using_only_their_linear_terms() {
    let instance = model(vec![Constraint::less_than_or_equal_to_zero(
        123.into(),
        Function::from(linear!(17) * linear!(105)),
    )]);
    assert!(
        classify(&instance)
            .unwrap_err()
            .to_string()
            .contains("Constraint 123: nonlinear")
    );
}

#[test]
fn solve_still_enforces_generic_rows_and_returns_original_ids() -> Result<()> {
    // Exactly-one alone prefers x105=1 (cost 1). The generic covering row
    // requires x17=1 (cost 2); dropping it would return the wrong solution.
    let instance = model(vec![
        row(3, true, &[(17, 1.0), (105, 1.0)], 1.0),
        row(9, false, &[(17, -1.0)], -1.0),
        row(22, true, &[(999, 1.0)], 0.0),
    ]);
    let state = crate::solve(&instance, 5.0, 42)?;
    assert_eq!(
        state.entries,
        HashMap::from([(17, 1.0), (105, 0.0), (999, 0.0)])
    );
    assert_eq!(instance.constraints().len(), 3);
    Ok(())
}

fn named(mut row: Constraint, name: &str, indices: &[i64]) -> Constraint {
    row.name = Some(name.into());
    row.subscripts = indices.to_vec();
    row
}

fn indexed_model(rows: Vec<Constraint>, starts: &[(u64, i64, i64)]) -> Instance {
    let variables = starts
        .iter()
        .map(|&(id, job, time)| {
            let mut v = DecisionVariable::binary(id.into());
            v.metadata.name = Some("x".into());
            v.metadata.subscripts = vec![job, time];
            (id.into(), v)
        })
        .collect();
    Instance::new(
        Sense::Minimize,
        Function::Zero,
        variables,
        rows.into_iter().map(|c| (c.id, c)).collect(),
    )
    .unwrap()
}

fn job_model(rows: Vec<Constraint>) -> Instance {
    indexed_model(rows, &[(17, 2, 0), (105, 2, 1), (999, 8, 0), (2001, 8, 1)])
}

#[test]
fn known_names_require_matching_structure_and_preserve_business_indices() -> Result<()> {
    // One valid example of every actual name, including all three index layouts.
    use ConstraintKind as K;
    let cases = vec![
        (
            named(
                row(0, true, &[(17, 1.0), (105, 1.0)], 1.0),
                "one_start_per_order",
                &[2],
            ),
            K::Assignment { job: Some(2) },
        ),
        (
            named(row(1, true, &[(17, 1.0)], 0.0), "release_date", &[2, 0]),
            K::ReleaseDate { job: 2, time: 0 },
        ),
        (
            named(
                row(2, true, &[(105, 1.0)], 0.0),
                "completion_deadline",
                &[2, 1],
            ),
            K::CompletionDeadline { job: 2, time: 1 },
        ),
        (
            named(row(3, true, &[(999, 1.0)], 0.0), "start_blackout", &[8, 0]),
            K::StartBlackout { job: 8, time: 0 },
        ),
        (
            named(
                row(4, false, &[(17, 1.0), (999, 1.0)], 1.0),
                "line_capacity",
                &[4, 0],
            ),
            K::LineCapacity { line: 4, time: 0 },
        ),
        (
            named(
                row(5, false, &[(105, 1.0), (2001, 1.0)], 1.0),
                "crew_capacity",
                &[9, 1],
            ),
            K::CrewCapacity { crew: 9, time: 1 },
        ),
        (
            named(
                row(6, false, &[(105, 2.0), (2001, 3.0)], 4.0),
                "regional_outage",
                &[3, 1],
            ),
            K::RegionalOutage { region: 3, time: 1 },
        ),
        (
            named(
                row(7, false, &[(17, 2.0), (2001, 1.0)], 3.0),
                "delayed_acceptance_review",
                &[3, 2],
            ),
            K::DelayedReview {
                region: 3,
                review_time: 2,
            },
        ),
        (
            named(
                row(8, false, &[(105, 1.0), (2001, 1.0)], 2.0),
                "contractor_site_entry",
                &[3, 11, 1],
            ),
            K::ContractorEntry {
                region: 3,
                contractor: 11,
                time: 1,
            },
        ),
        (
            named(
                row(
                    9,
                    false,
                    &[(17, 2.0), (105, 2.0), (999, 3.0), (2001, 3.0)],
                    5.0,
                ),
                "cumulative_parts_stock",
                &[7, 1],
            ),
            K::CumulativeStock {
                part: 7,
                through_time: 1,
            },
        ),
    ];
    let expected: Vec<_> = cases.iter().map(|(_, kind)| *kind).collect();
    let s = classify(&job_model(cases.into_iter().map(|(r, _)| r).collect()))?;
    for (row, expected) in s.rows.iter().zip(expected) {
        assert_eq!(row.classification.kind, expected, "{:?}", row.name);
        assert_eq!(row.classification.evidence, Evidence::NamedStructure);
        assert!(row.classification.metadata_rejection.is_none());
    }
    assert_eq!(s.job_starts[&105], JobStart { job: 2, time: 1 });
    assert_eq!(s.rows[8].subscripts, vec![3, 11, 1]);
    assert!(
        s.rows[7]
            .classification
            .kind
            .extra_data_needed()
            .unwrap()
            .contains("review_lag")
    );
    Ok(())
}

#[test]
fn fallback_works_without_known_constraint_names() -> Result<()> {
    use ConstraintKind as K;
    let s = classify(&job_model(vec![
        row(0, true, &[(17, -2.0), (105, -2.0)], -2.0),
        named(
            row(1, false, &[(17, 2.0), (999, 2.0)], 2.0),
            "new_customer_rule",
            &[],
        ),
        row(2, false, &[(105, 2.0), (2001, 3.0)], 9.0),
        row(
            3,
            false,
            &[(17, 2.0), (105, 2.0), (999, 3.0), (2001, 3.0)],
            9.0,
        ),
    ]))?;
    assert_eq!(
        s.rows
            .iter()
            .map(|r| r.classification.kind)
            .collect::<Vec<_>>(),
        vec![
            K::Assignment { job: Some(2) },
            K::AtMostOne,
            K::Packing,
            K::CumulativeCapacity { through_time: 1 },
        ]
    );
    assert!(
        s.rows
            .iter()
            .all(|r| r.classification.evidence == Evidence::StructuralFallback)
    );
    // Fully anonymous binaries still support algebraic assignment recognition.
    let anonymous = classify(&model(vec![row(0, true, &[(17, 1.0), (105, 1.0)], 1.0)]))?;
    assert_eq!(
        anonymous.rows[0].classification.kind,
        K::Assignment { job: None }
    );
    Ok(())
}

#[test]
fn similar_named_equalities_and_constant_rows_remain_unknown() -> Result<()> {
    // A convincing name cannot turn unequal weights or a mixed-sign row into
    // assignment/capacity structure. Empty rows supply no variable evidence.
    let s = classify(&job_model(vec![
        named(
            row(0, true, &[(17, 1.0), (105, 1.0 + 1e-10)], 1.0),
            "one_start_per_order",
            &[2],
        ),
        named(
            row(1, true, &[(17, 2.0), (105, 1.0)], 1.0),
            "one_start_per_order",
            &[2],
        ),
        named(
            row(2, false, &[(17, 1.0), (999, -1.0)], 1.0),
            "line_capacity",
            &[4, 0],
        ),
        named(
            row(3, false, &[], 0.0),
            "delayed_acceptance_review",
            &[3, 0],
        ),
    ]))?;
    assert!(
        s.rows
            .iter()
            .all(|r| r.classification.kind == ConstraintKind::Unknown)
    );
    assert!(
        s.rows
            .iter()
            .all(|r| r.classification.metadata_rejection.is_some())
    );
    assert_eq!(s.rows[0].name.as_deref(), Some("one_start_per_order"));
    assert_eq!(s.rows.len(), 4); // Unknown never means discarded.
    Ok(())
}

#[test]
fn invalid_name_indices_fall_back_without_claiming_business_meaning() -> Result<()> {
    let s = classify(&job_model(vec![
        named(
            row(0, false, &[(17, 1.0), (999, 1.0)], 1.0),
            "crew_capacity",
            &[9, 1],
        ),
        named(
            row(1, false, &[(17, 2.0), (999, 3.0)], 9.0),
            "regional_outage",
            &[3],
        ),
        named(row(2, true, &[(17, 1.0)], 0.0), "release_date", &[-1, 0]),
        named(row(3, true, &[(17, 1.0)], 0.0), "start_blackout", &[8, 0]),
    ]))?;
    assert_eq!(s.rows[0].classification.kind, ConstraintKind::AtMostOne);
    assert_eq!(s.rows[1].classification.kind, ConstraintKind::Packing);
    assert_eq!(s.rows[2].classification.kind, ConstraintKind::FixedZero);
    assert_eq!(s.rows[3].classification.kind, ConstraintKind::FixedZero);
    assert!(
        s.rows
            .iter()
            .all(|r| r.classification.metadata_rejection.is_some())
    );
    Ok(())
}

#[test]
fn partial_job_or_mixed_jobs_cannot_become_a_job_assignment() -> Result<()> {
    let s = classify(&job_model(vec![
        named(row(0, true, &[(17, 1.0)], 1.0), "one_start_per_order", &[2]),
        named(
            row(1, true, &[(17, 1.0), (999, 1.0)], 1.0),
            "one_start_per_order",
            &[2],
        ),
    ]))?;
    for r in &s.rows {
        // Algebraic exactly-one is valid; a full job/start-time interpretation isn't.
        assert_eq!(
            r.classification.kind,
            ConstraintKind::Assignment { job: None }
        );
        assert_eq!(r.classification.evidence, Evidence::StructuralFallback);
        assert!(r.classification.metadata_rejection.is_some());
    }
    Ok(())
}

#[test]
fn prefix_and_review_checks_reject_missing_slots_and_wrong_weights() -> Result<()> {
    let s = classify(&job_model(vec![
        named(
            row(0, false, &[(105, 2.0)], 9.0),
            "cumulative_parts_stock",
            &[7, 1],
        ),
        named(
            row(1, false, &[(17, 2.0), (105, 3.0)], 9.0),
            "cumulative_parts_stock",
            &[7, 1],
        ),
        named(
            row(2, false, &[(17, 2.0), (105, 3.0)], 9.0),
            "delayed_acceptance_review",
            &[3, 2],
        ),
        named(
            row(3, false, &[(105, 2.0)], 9.0),
            "delayed_acceptance_review",
            &[3, 0],
        ),
        named(
            row(4, false, &[(105, 2.0), (2001, 1.0)], 9.0),
            "contractor_site_entry",
            &[3, 11, 1],
        ),
    ]))?;
    assert!(
        s.rows
            .iter()
            .all(|r| r.classification.kind == ConstraintKind::Packing)
    );
    assert!(
        s.rows
            .iter()
            .all(|r| r.classification.metadata_rejection.is_some())
    );
    Ok(())
}

#[test]
fn duplicate_job_time_labels_disable_semantic_mapping() -> Result<()> {
    let instance = indexed_model(
        vec![named(
            row(0, true, &[(17, 1.0), (105, 1.0)], 1.0),
            "one_start_per_order",
            &[2],
        )],
        &[(17, 2, 0), (105, 2, 0)],
    );
    let s = classify(&instance)?;
    assert!(s.job_starts.is_empty());
    assert_eq!(
        s.rows[0].classification.kind,
        ConstraintKind::Assignment { job: None }
    );
    assert!(s.rows[0].classification.metadata_rejection.is_some());
    Ok(())
}
