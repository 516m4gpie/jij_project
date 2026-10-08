//! Effective domains and sparse canonical effects are the heuristic trust boundary.
use super::*;
use crate::test_support::{model, named, row, schedule, variables};
use crate::classify::classify;
use anyhow::Result;
use ommx::{ATol, Bound, DecisionVariable, Sense};

// Original bounds, current bounds and forbidden rows intersect. A forced but
// forbidden start stays an explicit empty effective domain, never resurrected.
#[test]
fn effective_domains_intersect_all_exclusions_without_losing_original_ids() -> Result<()> {
    let mut vars = variables(&[(17, 1, 0), (105, 1, 1), (203, 1, 2), (901, 1, 3)]);
    vars.insert(17.into(), vars[&17.into()].clone()
        .with_bound(Bound::new(0.0, 0.0)?, ATol::default())?);
    vars.insert(9001.into(), DecisionVariable::binary(9001.into()));
    let instance = model(vars,
        vec![named(row(10, true, &[(17, 1.0), (105, 1.0), (203, 1.0), (901, 1.0)], 1.0),
                  "one_start_per_order", &[1]), row(20, false, &[(105, 2.0)], 0.0)],
        &[], Sense::Minimize);
    let structure = classify(&instance)?;
    let bounds = Bounds::from([(17, (0.0, 1.0)), (203, (0.0, 0.0))]);
    let view = LiftedModel::build(&instance, &structure, Some(&bounds));
    assert_eq!(view.job(1).unwrap().variable_ids, vec![17, 105, 203, 901]);
    assert_eq!(view.effective_candidates(1).unwrap(), &[StartCandidate { time: 3, variable_id: 901 }]);
    assert!(view.is_forbidden_start(105));
    assert_eq!(view.unlifted_variables(), &[9001]);
    let forced = Bounds::from([(105, (1.0, 1.0))]);
    let blocked = LiftedModel::build(&instance, &structure, Some(&forced));
    assert!(blocked.job_domain(1).unwrap().is_empty());
    assert_eq!(blocked.empty_job_domains().count(), 1);
    assert_eq!(instance.decision_variables()[&17.into()].bound().upper(), 0.0);
    Ok(())
}

// Overlapping assignment rows cannot grant two jobs ownership of a binary.
// Bad business indices alone still permit an exact structural fallback.
#[test]
fn ambiguous_ownership_is_rejected_but_bad_labels_can_fall_back() -> Result<()> {
    let starts = [(17, 1, 0), (105, 1, 1), (203, 1, 2)];
    let instance = model(variables(&starts),
        vec![row(1, true, &[(17, 1.0), (105, 1.0), (203, 1.0)], 1.0),
             row(2, true, &[(17, 1.0), (105, 1.0)], 1.0)], &[], Sense::Minimize);
    let structure = classify(&instance)?;
    let view = LiftedModel::build(&instance, &structure, None);
    assert!(view.jobs().is_empty());
    assert!(!view.skipped_groups().is_empty());
    let instance = model(variables(&starts),
        vec![named(row(1, true, &[(17, 1.0), (105, 1.0), (203, 1.0)], 1.0),
            "one_start_per_order", &[999])], &[], Sense::Minimize);
    let structure = classify(&instance)?;
    let view = LiftedModel::build(&instance, &structure, None);
    assert!(view.job(1).is_some());
    assert!(view.job(999).is_none());
    Ok(())
}

// Named views and generic rows must refer to the same original coefficients;
// zero-capacity resource/checkpoint rows remain discoverable and forbid starts.
#[test]
fn cached_effects_and_resource_indexes_match_canonical_rows() -> Result<()> {
    let instance = schedule(&[(17, 1, 0), (105, 1, 1)], vec![
        named(row(1, false, &[(17, 2.0)], 0.0), "regional_outage", &[3, 0]),
        named(row(2, false, &[(17, 2.0)], 0.0), "cumulative_parts_stock", &[7, 0]),
        named(row(3, false, &[(17, 2.0), (105, 2.0)], 2.0), "cumulative_parts_stock", &[7, 1]),
        row(4, false, &[(105, -1.0), (17, 2.0)], 0.0),
    ], &[], Sense::Minimize);
    let structure = classify(&instance)?;
    let view = LiftedModel::build(&instance, &structure, None);
    for (&id, rows) in &structure.variable_rows {
        let effects = view.candidate_effects(id).unwrap();
        assert_eq!(effects.row_effects.iter().map(|e| e.row_index).collect::<Vec<_>>(), *rows);
        for effect in &effects.row_effects {
            let coefficient = structure.rows[effect.row_index].terms.iter()
                .find(|(variable, _)| *variable == id).unwrap().1;
            assert_eq!(effect.coefficient, coefficient);
        }
    }
    assert_eq!(view.forbidden_start(17).unwrap().source_rows, vec![0, 1]);
    assert_eq!(view.resource_slots_for_variable(17).count(), 1);
    assert_eq!(view.cumulative_checkpoints_for_variable(17).count(), 2);
    assert_eq!(view.cumulative_resource(7).unwrap().checkpoint_rows, vec![1, 2]);
    Ok(())
}
