//! Provided validation; candidates do not need to edit this file.
use anyhow::{Result, ensure};
use ommx::{Constraint, Equality, Function, Sense};
use ommx::{Instance, v1::State};
use std::collections::BTreeMap;

fn label(name: Option<&str>, subscripts: &[i64], id: u64) -> String {
    let name = name
        .map(str::to_owned)
        .unwrap_or_else(|| format!("id={id}"));
    if subscripts.is_empty() {
        name
    } else {
        format!(
            "{}[{}]",
            name,
            subscripts
                .iter()
                .map(i64::to_string)
                .collect::<Vec<_>>()
                .join(",")
        )
    }
}

fn expression_preview(function: &Function, instance: &Instance) -> String {
    if function.as_linear().is_none() {
        return "[nonlinear expression; inspect the original model]".into();
    }
    let mut text = function.constant_term().to_string();
    let count = function.linear_terms().count();
    for (id, coefficient) in function.linear_terms().take(6) {
        let variable = &instance.decision_variables()[&id];
        let name = label(
            variable.metadata.name.as_deref(),
            &variable.metadata.subscripts,
            id.into_inner(),
        );
        text.push_str(&format!(" {:+}*{name}", coefficient.into_inner()));
    }
    if count > 6 {
        text.push_str(&format!(" ... [{} terms omitted]", count - 6));
    }
    text
}

/// Print bounded previews. The complete original model is still passed to solve().
pub fn print_model(instance: &Instance, filename: &str) {
    eprintln!("\nModel: {filename}");
    let mut kinds = BTreeMap::new();
    for variable in instance.decision_variables().values() {
        *kinds
            .entry(format!("{:?}", variable.kind()).to_lowercase())
            .or_insert(0) += 1;
    }
    eprintln!(
        "Variables: {} ({})",
        instance.decision_variables().len(),
        kinds
            .iter()
            .map(|(name, count)| format!("{name}: {count}"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    let equalities = instance
        .constraints()
        .values()
        .filter(|c| c.equality == Equality::EqualToZero)
        .count();
    eprintln!(
        "Constraints: {} (equalities: {equalities}, inequalities: {})",
        instance.constraints().len(),
        instance.constraints().len() - equalities
    );
    eprintln!("Variable examples (original IDs and bounds):");
    for (id, variable) in instance.decision_variables().iter().take(5) {
        let name = label(
            variable.metadata.name.as_deref(),
            &variable.metadata.subscripts,
            id.into_inner(),
        );
        eprintln!(
            "  {name}: id={id}, bounds=[{}, {}]",
            variable.bound().lower(),
            variable.bound().upper()
        );
    }
    let sense = if instance.sense() == Sense::Minimize {
        "minimize"
    } else {
        "maximize"
    };
    eprintln!("Objective: {sense}");
    eprintln!(
        "  Expression preview: {}",
        expression_preview(instance.objective(), instance)
    );
    eprintln!(
        "  Linear terms: {}; constant: {}",
        instance.objective().linear_terms().count(),
        instance.objective().constant_term()
    );
    let mut families: BTreeMap<&str, (usize, &Constraint)> = BTreeMap::new();
    for constraint in instance.constraints().values() {
        let name = constraint.name.as_deref().unwrap_or("(unnamed)");
        let (count, example) = families.entry(name).or_insert((0, constraint));
        *count += 1;
        // Prefer a row with variables over an empty, constant-only capacity row.
        if example.function.degree() == 0_u32 && constraint.function.degree() > 0_u32 {
            *example = constraint;
        }
    }
    eprintln!("Constraint families (one equation preview per family):");
    for (name, (count, example)) in families {
        let relation = if example.equality == Equality::EqualToZero {
            "=="
        } else {
            "<="
        };
        eprintln!("  {name}: {count} rows");
        eprintln!(
            "    {} (id={}): {} {relation} 0",
            label(
                example.name.as_deref(),
                &example.subscripts,
                example.id.into_inner()
            ),
            example.id,
            expression_preview(&example.function, instance)
        );
    }
    eprintln!("Previews show at most 6 terms per expression. solve() receives every term.");
    eprintln!("Calling your solve() function in solvers/rust/src/solver.rs ...");
}

pub fn print_result(summary: &serde_json::Value) {
    eprintln!("\nResult (evaluated by OMMX):");
    eprintln!("  Feasible: {}", summary["feasible"]);
    let suffix = if summary["feasible"] == true {
        ""
    } else {
        " (infeasible assignment; not a valid scheduling cost)"
    };
    eprintln!("  Objective: {}{suffix}", summary["objective"]);
    eprintln!(
        "  Violated constraints: {}",
        summary["violated_constraints"]
    );
    if let Some(examples) = summary["violation_examples"].as_array() {
        for example in examples {
            eprintln!(
                "    {}{}: f(x) = {}",
                example["name"].as_str().unwrap_or("(unnamed)"),
                example["subscripts"],
                example["value"]
            );
        }
    }
    eprintln!(
        "  Saved Solution: {}",
        summary["result_artifact"].as_str().unwrap_or("")
    );
}
/// Require a complete finite assignment before the SDK evaluates it.
pub fn validate_state(instance: &Instance, state: &State) -> Result<()> {
    ensure!(
        state.entries.len() == instance.decision_variables().len(),
        "State must contain every original variable ID exactly once"
    );
    for id in instance.decision_variables().keys() {
        let value = state
            .entries
            .get(&id.into_inner())
            .ok_or_else(|| anyhow::anyhow!("Missing variable ID {id}"))?;
        ensure!(value.is_finite(), "Non-finite value for variable {id}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use maintenance::solve;
    use ommx::{ATol, DecisionVariable, Evaluate, Function, Sense, VariableID};
    use std::collections::{BTreeMap, HashMap};

    #[test]
    fn sdk_checks_domains_and_state_ids() -> Result<()> {
        let id = VariableID::from(17);
        let instance = Instance::new(
            Sense::Minimize,
            Function::default(),
            BTreeMap::from([(id, DecisionVariable::binary(id))]),
            BTreeMap::new(),
        )?;
        let dummy = solve(&instance, 1.0, 42)?;
        assert_eq!(dummy.entries, HashMap::from([(17, 0.0)]));
        validate_state(&instance, &dummy)?;
        assert!(instance.evaluate(&dummy, ATol::new(1e-6)?)?.feasible());
        for value in [0.5, 2.0, -1.0] {
            let state = State::from(HashMap::from([(17, value)]));
            assert!(!instance.evaluate(&state, ATol::new(1e-6)?)?.feasible());
        }
        for entries in [
            HashMap::new(),
            HashMap::from([(18, 0.0)]),
            HashMap::from([(17, f64::NAN)]),
        ] {
            assert!(validate_state(&instance, &State::from(entries)).is_err());
        }
        Ok(())
    }
}
