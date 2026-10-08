//! Test the complete repair transaction, not legacy constructor choices.
use super::*;
use crate::test_support::{assert_cache, feasible_objective, row, schedule, seeded};

// A violated packing row has a one-job repair. Recompute rows/objective from
// original coefficients afterward, including both objective senses.
#[test]
fn greedy_repair_reaches_feasibility_and_updates_all_caches() -> Result<()> {
    for sense in [Sense::Minimize, Sense::Maximize] {
        let instance = schedule(&[(17, 1, 0), (105, 1, 1), (203, 2, 0), (204, 2, 1)],
            vec![row(1, false, &[(17, 1.0), (203, 1.0)], 1.0)],
            &[(105, 2.0), (204, 5.0)], sense);
        let structure = crate::classify::classify(&instance)?;
        let view = LiftedModel::build(&instance, &structure, None);
        let input = seeded(&instance, &view, &[(1, 0), (2, 0)])?;
        assert!(!input.diagnostics.initially_feasible);
        let result = repair(&instance, &view, input, RepairConfig::default())?;
        assert_eq!(result.diagnostics.termination, RepairTermination::Repaired);
        assert_eq!(result.diagnostics.moves_applied, 1);
        assert!(result.diagnostics.final_feasible);
        assert_eq!(feasible_objective(&instance, result.feasible_incumbent().unwrap())?,
            if sense == Sense::Minimize { 9.0 } else { 12.0 });
        assert_cache(&instance, &view, &result.state)?;
    }
    Ok(())
}

// Fixing a target capacity row must not create a worse generic-row violation.
// A zero budget must also leave the complete infeasible seed intact, not certify it.
#[test]
fn blocked_or_interrupted_repair_preserves_the_seed_without_false_feasibility() -> Result<()> {
    let instance = schedule(&[(17, 1, 0), (105, 1, 1)],
        vec![row(1, false, &[(17, 1.0)], 0.5),
             row(2, false, &[(17, -1.0)], -1.0)], &[], Sense::Minimize);
    let structure = crate::classify::classify(&instance)?;
    let view = LiftedModel::build(&instance, &structure, None);
    for (seconds, max_moves) in [(10.0, 100), (0.0, 100), (10.0, 0)] {
        let input = seeded(&instance, &view, &[(1, 0)])?;
        let before = input.state.assignment().entries.clone();
        let result = repair_with_time_limit(&instance, &view, input,
            RepairConfig { max_moves }, seconds)?;
        assert_eq!(result.state.assignment().entries, before);
        assert_eq!(result.diagnostics.moves_applied, 0);
        assert!(!result.diagnostics.final_feasible);
        assert!(result.feasible_incumbent().is_none());
        assert_cache(&instance, &view, &result.state)?;
    }
    Ok(())
}
