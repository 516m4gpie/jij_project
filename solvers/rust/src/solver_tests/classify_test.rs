//! Algebra is authoritative; names only provide validated semantic annotations.
use super::*;
use ommx::{Constraint, DecisionVariable, Function, Sense, coeff, linear};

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

// Exact equal coefficients may be normalized; nearly matching coefficients must stay generic.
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

// One compact table exercises every supported named constraint family and its business indices.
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

// Rejected metadata cannot override coefficients, and nonlinear input cannot
// silently become a linear model. Both are correctness boundaries for lifting.
#[test]
fn misleading_names_and_unsupported_algebra_are_not_trusted() -> Result<()> {
    let instance = job_model(vec![
        named(row(0, true, &[(17, 1.0), (105, 1.0)], 1.0), "one_start_per_order", &[999]),
        named(row(1, false, &[(17, -1.0), (999, -1.0)], -1.0), "crew_capacity", &[9, 0]),
        row(2, false, &[], -1.0),
    ]);
    let s = classify(&instance)?;
    assert_eq!(s.rows[0].classification.evidence, Evidence::StructuralFallback);
    assert!(s.rows[0].classification.metadata_rejection.is_some());
    assert_eq!(s.rows[0].classification.kind, ConstraintKind::Assignment { job: Some(2) });
    assert!(s.rows[1].has(ConstraintTag::Generic));
    assert!(s.rows[1].classification.metadata_rejection.is_some());
    assert_eq!(s.rows[1].terms, vec![(17, -1.0), (999, -1.0)]);
    assert_eq!(s.rows[1].rhs, -1.0);
    assert!(s.rows[2].terms.is_empty());
    assert_eq!(s.rows[2].rhs, -1.0); // Contradictory constant row must survive.
    let nonlinear = model(vec![Constraint::less_than_or_equal_to_zero(99.into(),
        Function::from(linear!(17) * linear!(105)))]);
    assert!(classify(&nonlinear).is_err());
    Ok(())
}
