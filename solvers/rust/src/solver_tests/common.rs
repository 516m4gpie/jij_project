//! Small shared fixtures. OMMX evaluation is the independent feasibility oracle.
use crate::{classify::classify, constructive::{self, ConstructedCandidate, HeuristicState}, lifted::LiftedModel};
use anyhow::Result;
use ommx::{ATol, Constraint, DecisionVariable, Evaluate, Function, Instance, Sense, VariableID, coeff, linear, v1::State};
use std::collections::{BTreeMap, HashMap};

pub fn expression(terms: &[(u64, f64)], constant: f64) -> Function {
    let mut f = Function::Zero;
    if constant != 0.0 { f += Function::from(coeff!(constant)); }
    for &(id, a) in terms {
        if a != 0.0 { f += Function::from(coeff!(a) * linear!(id)); }
    }
    f
}

pub fn row(id: u64, equal: bool, terms: &[(u64, f64)], rhs: f64) -> Constraint {
    let f = expression(terms, -rhs);
    if equal { Constraint::equal_to_zero(id.into(), f) }
    else { Constraint::less_than_or_equal_to_zero(id.into(), f) }
}

pub fn named(mut row: Constraint, name: &str, indices: &[i64]) -> Constraint {
    row.name = Some(name.into());
    row.subscripts = indices.to_vec();
    row
}

pub fn variables(starts: &[(u64, i64, i64)]) -> BTreeMap<VariableID, DecisionVariable> {
    starts.iter().map(|&(id, job, time)| {
        let mut v = DecisionVariable::binary(id.into());
        v.metadata.name = Some("x".into());
        v.metadata.subscripts = vec![job, time];
        (id.into(), v)
    }).collect()
}

pub fn model(vars: BTreeMap<VariableID, DecisionVariable>, rows: Vec<Constraint>,
    costs: &[(u64, f64)], sense: Sense) -> Instance {
    Instance::new(sense, expression(costs, 7.0), vars,
        rows.into_iter().map(|r| (r.id, r)).collect()).unwrap()
}

pub fn schedule(starts: &[(u64, i64, i64)], mut rows: Vec<Constraint>,
    costs: &[(u64, f64)], sense: Sense) -> Instance {
    let mut jobs = BTreeMap::<i64, Vec<(u64, f64)>>::new();
    for &(id, job, _) in starts { jobs.entry(job).or_default().push((id, 1.0)); }
    for (index, (job, terms)) in jobs.into_iter().enumerate() {
        rows.push(named(row(10_000 + index as u64, true, &terms, 1.0),
            "one_start_per_order", &[job]));
    }
    model(variables(starts), rows, costs, sense)
}

pub fn assignment(instance: &Instance, ones: &[u64]) -> State {
    State::from(instance.decision_variables().keys().map(|id| {
        (id.into_inner(), if ones.contains(&id.into_inner()) { 1.0 } else { 0.0 })
    }).collect::<HashMap<_, _>>())
}

pub fn feasible_objective(instance: &Instance, state: &State) -> Result<f64> {
    assert_eq!(state.entries.len(), instance.decision_variables().len());
    for id in instance.decision_variables().keys() {
        let value = state.entries[&id.into_inner()];
        assert!(value == 0.0 || value == 1.0);
    }
    let result = instance.evaluate(state, ATol::new(1e-6)?)?;
    assert!(result.feasible());
    Ok(*result.objective())
}

/// Build a complete, possibly infeasible repair input without relying on the
/// constructor's preferred ordering or tie breaks.
pub fn seeded(instance: &Instance, view: &LiftedModel<'_>, choices: &[(i64, i64)])
    -> Result<ConstructedCandidate> {
    let mut candidate = constructive::construct(instance, view)?;
    assert!(candidate.diagnostics.complete);
    let costs: HashMap<_, _> = instance.objective().linear_terms()
        .map(|(id, a)| (id.into_inner(), a.into_inner())).collect();
    for &(job, time) in choices {
        let from = candidate.state.selected()[&job].unwrap();
        let to = *view.job_domain(job).unwrap().candidate(time).unwrap();
        if from != to {
            let delta = costs.get(&to.variable_id).copied().unwrap_or(0.0)
                - costs.get(&from.variable_id).copied().unwrap_or(0.0);
            candidate.state.move_selection(view, job, from, to, delta)?;
        }
    }
    let evaluated = instance.evaluate(candidate.state.assignment(), ATol::new(1e-6)?)?;
    candidate.diagnostics.initially_feasible = evaluated.feasible();
    candidate.diagnostics.objective = *evaluated.objective();
    Ok(candidate)
}

pub fn assert_cache(instance: &Instance, view: &LiftedModel<'_>, state: &HeuristicState) -> Result<()> {
    let entries = &state.assignment().entries;
    assert_eq!(entries.len(), instance.decision_variables().len());
    for (&job, choice) in view.jobs() {
        let selected = state.selected()[&job].expect("complete job selection");
        assert_eq!(view.job_domain(job).unwrap().candidate(selected.time), Some(&selected));
        for &id in &choice.variable_ids {
            assert_eq!(entries[&id], if id == selected.variable_id { 1.0 } else { 0.0 });
        }
    }
    for (r, row) in view.structure().rows.iter().enumerate() {
        let actual: f64 = row.terms.iter().map(|(id, a)| entries[id] * a).sum();
        assert!((state.row_activities()[r] - actual).abs() < 1e-9, "row {r}");
    }
    let actual = instance.evaluate(state.assignment(), ATol::new(1e-6)?)?;
    assert!((state.objective() - actual.objective()).abs() < 1e-9);
    Ok(())
}

/// A->slot 1 ejects B->slot 2. C is fixed at slot 0. The seed A0/B1/C0
/// cannot be improved by any single move, but a two-job chain repairs it.
pub fn chain_model() -> Instance {
    schedule(&[(17, 1, 0), (105, 1, 1), (203, 2, 1), (204, 2, 2), (901, 3, 0)],
        vec![row(1, false, &[(17, 1.0), (901, 1.0)], 1.0),
             row(2, false, &[(105, 1.0), (203, 1.0)], 1.0)], &[], Sense::Minimize)
}

pub fn swap_model(sense: Sense, blocked: bool) -> Instance {
    let mut rows = vec![row(1, false, &[(17, 1.0), (203, 1.0)], 1.0),
        row(2, false, &[(105, 1.0), (204, 1.0)], 1.0)];
    // A signed, generic row forbids the otherwise improving swap.
    if blocked { rows.push(row(3, false, &[(203, 1.0), (17, -1.0)], 0.0)); }
    let cost = if sense == Sense::Minimize { 5.0 } else { -5.0 };
    schedule(&[(17, 1, 0), (105, 1, 1), (203, 2, 0), (204, 2, 1)],
        rows, &[(17, cost)], sense)
}

pub fn choice_model(sense: Sense) -> Instance {
    model([17_u64, 105].into_iter().map(|id|
        (id.into(), DecisionVariable::binary(id.into()))).collect(),
        vec![row(1, true, &[(17, 1.0), (105, 1.0)], 1.0)],
        &[(17, 2.0), (105, 5.0)], sense)
}

pub fn lift(instance: &Instance) -> crate::classify::Structure {
    classify(instance).unwrap()
}
