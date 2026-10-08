//! The static constructor remains a public API; dynamic construction is covered
//! in pipeline_test.rs. Do not pin heuristic tie breaks or internal scores.
use super::*;
use crate::test_support::{assignment, assert_cache, feasible_objective, schedule};

// Independent jobs must respect objective sense and the original objective offset.
#[test]
fn static_construction_returns_complete_original_model_assignments() -> Result<()> {
    for sense in [Sense::Minimize, Sense::Maximize] {
        let instance = schedule(&[(17, 1, 0), (105, 1, 1)], vec![], &[(17, 5.0)], sense);
        let structure = crate::classify::classify(&instance)?;
        let lifted = LiftedModel::build(&instance, &structure, None);
        let result = construct(&instance, &lifted)?;
        assert!(result.diagnostics.complete);
        let value = feasible_objective(&instance, result.feasible_incumbent().unwrap())?;
        assert_eq!(value, if sense == Sense::Minimize { 7.0 } else { 12.0 });
        assert_cache(&instance, &lifted, &result.state)?;
    }
    Ok(())
}

// Failed transactions must change neither binaries, selections, activities nor
// objective. A valid move must update all four consistently.
#[test]
fn semantic_state_moves_are_atomic_and_keep_caches_consistent() -> Result<()> {
    let instance = schedule(&[(17, 1, 0), (105, 1, 1), (203, 2, 0), (204, 2, 1)],
        vec![], &[(17, 5.0), (105, 2.0)], Sense::Minimize);
    let structure = crate::classify::classify(&instance)?;
    let view = LiftedModel::build(&instance, &structure, None);
    let seed = assignment(&instance, &[17, 203]);
    let mut state = HeuristicState::from_feasible_assignment(&instance, &view, &seed)?;
    let from = state.selected()[&1].unwrap();
    let to = *view.job_domain(1).unwrap().candidate(1).unwrap();
    let wrong_owner = *view.job_domain(2).unwrap().candidate(1).unwrap();
    let before = state.clone();
    for (target, delta) in [(wrong_owner, 0.0), (to, f64::NAN)] {
        assert!(state.move_selection(&view, 1, from, target, delta).is_err());
        assert_eq!(state.assignment().entries, before.assignment().entries);
        assert_eq!(state.selected(), before.selected());
        assert_eq!(state.row_activities(), before.row_activities());
        assert_eq!(state.objective(), before.objective());
    }
    state.move_selection(&view, 1, from, to, -3.0)?;
    assert_cache(&instance, &view, &state)?;
    assert_eq!(feasible_objective(&instance, state.assignment())?, 9.0);
    Ok(())
}
