//! This API is still exported, even though solver.rs no longer runs reopt.
use super::*;
use crate::test_support::{choice_model, feasible_objective};

fn options() -> Options { Options { time_limit: 10.0, node_limit: None, seed: 23 } }

// A restricted proof must stay local; unrestricted B&B may improve its incumbent.
#[test]
fn restricted_proof_does_not_escape_into_full_search() -> Result<()> {
    for sense in [Sense::Minimize, Sense::Maximize] {
        let instance = choice_model(sense);
        let fix = if sense == Sense::Minimize { 0.0 } else { 1.0 };
        let local = solve_with_options_and_fixings(&instance, options(),
            &Bounds::from([(17, (fix, fix))]))?;
        assert_eq!(local.scope, SearchScope::RootRestricted);
        assert_eq!(local.termination, Termination::Optimal);
        assert_eq!(local.to_json()["bound_scope"], "restricted_neighborhood");
        let global = solve_with_options_and_incumbent(&instance, options(), local.incumbent.as_ref())?;
        assert_eq!(global.scope, SearchScope::OriginalModel);
        assert_eq!(global.root_fixed_variables, 0);
        assert_eq!(global.termination, Termination::Optimal);
        let expected = if sense == Sense::Minimize { 9.0 } else { 12.0 };
        assert_eq!(global.objective, Some(expected));
        assert_eq!(feasible_objective(&instance, global.incumbent.as_ref().unwrap())?, expected);
        assert_ne!(local.objective, global.objective);
    }
    Ok(())
}

// Reusing a workspace must rebuild changed fixings/radii. A center is guidance,
// never a feasible seed, and a radius-infeasible result is only local.
#[test]
fn centered_radius_and_exterior_reset_between_calls() -> Result<()> {
    let instance = choice_model(Sense::Minimize);
    let mut workspace = RestrictedSearch::new(&instance)?;
    for (fixings, radius, expected) in [
        (Bounds::from([(17, (0.0, 0.0))]), 0, None),
        (Bounds::from([(17, (0.0, 0.0))]), 1, Some(12.0)),
        (Bounds::new(), 0, Some(9.0)),
        (Bounds::from([(17, (0.0, 0.0))]), 0, None),
    ] {
        let center = CenteredNeighborhood { keep_values: vec![(17, 1)],
            unavoidable_changes: 0, max_changes: radius };
        let report = workspace.solve_centered(options(), &fixings, &center)?;
        assert_eq!(report.scope, SearchScope::RootRestricted);
        assert_eq!(report.objective, expected);
        assert!(!report.stats.warm_start_accepted);
        if let Some(value) = expected {
            assert_eq!(report.termination, Termination::Feasible);
            let state = report.incumbent.as_ref().unwrap();
            assert_eq!(feasible_objective(&instance, state)?, value);
            assert!(center.changes(state)? <= radius);
            assert!(report.best_bound.is_none());
        } else {
            assert_eq!(report.termination, Termination::Infeasible);
            assert!(report.incumbent.is_none());
        }
    }
    let stopped = workspace.solve(Options { time_limit: 0.0, ..options() },
        &Bounds::new(), SearchGoal::FirstFeasible)?;
    assert!(stopped.incumbent.is_none());
    assert!(stopped.best_bound.is_none());
    assert_eq!(stopped.stats.lp_solves, 0);
    Ok(())
}
