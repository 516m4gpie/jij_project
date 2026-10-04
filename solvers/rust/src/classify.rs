//! Minimal analysis of the original OMMX constraints.
//! Algebraic tags are supplemented by checked OMMX names and business indices.
//! No row or variable is removed, and no bounds are changed.
//! See semantics.rs for the small schema adapter.
use anyhow::{Result, ensure};
use ommx::{Equality, Instance, Kind, VariableID};
use std::collections::{BTreeMap, HashMap};

pub use crate::semantics::{Classification, ConstraintKind, Evidence, JobStart};

/// Tags may overlap: x <= 0 on a nonnegative domain is both FixedZero and
/// WeightedCapacity. Generic is used only when no specialized tag applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConstraintTag {
    FixedZero,
    ExactlyOne,
    AtMostOne,
    WeightedCapacity,
    Generic,
}

/// The original expression a*x + constant {=, <=} 0, stored as a*x {=, <=} rhs.
/// Equalities may be sign-flipped; inequalities are never sign-flipped.
#[derive(Debug)]
pub struct ClassifiedRow {
    pub constraint_id: u64,
    // Original labels are preserved even when their proposed meaning fails validation.
    pub name: Option<String>,
    pub subscripts: Vec<i64>,
    // Sorted original variable IDs and coefficients; no renumbering.
    pub terms: Vec<(u64, f64)>,
    pub rhs: f64,
    pub equality: Equality,
    pub tags: Vec<ConstraintTag>,
    pub classification: Classification,
}

impl ClassifiedRow {
    pub fn has(&self, tag: ConstraintTag) -> bool {
        self.tags.contains(&tag)
    }
}

/// Derived metadata kept beside the authoritative Instance, not a replacement.
#[derive(Debug)]
pub struct Structure {
    /// One entry for EVERY original active constraint, including generic rows.
    pub rows: Vec<ClassifiedRow>,
    /// Original variable ID -> indices into rows. Includes isolated variables.
    pub variable_rows: HashMap<u64, Vec<usize>>,
    /// Indices into rows; each row's terms give its exactly-one group members.
    pub exactly_one_rows: Vec<usize>,
    /// False if any variable belongs to more than one recognized group.
    /// A future lift must resolve those overlaps before assigning ownership.
    pub exactly_one_groups_disjoint: bool,
    /// Original ID -> unique binary x[j,t] metadata. No lifted decisions yet.
    pub job_starts: HashMap<u64, JobStart>,
}

/// Methods for counting and filtering the classified structures.
impl Structure {
    pub fn family_counts(&self) -> BTreeMap<&'static str, usize> {
        let mut counts = BTreeMap::new();
        for row in &self.rows {
            *counts.entry(row.classification.kind.family()).or_default() += 1;
        }
        counts
    }

    pub fn count(&self, tag: ConstraintTag) -> usize {
        self.rows.iter().filter(|row| row.has(tag)).count()
    }

    pub fn exactly_one_variable_count(&self) -> usize {
        self.variable_rows
            .values()
            .filter(|rows| {
                rows.iter()
                    .any(|&i| self.rows[i].has(ConstraintTag::ExactlyOne))
            })
            .count()
    }
}

/// Classify once at the start of solve(). This pass needs no business JSON.
/// Nonlinear/transformed input is rejected explicitly.
pub fn classify(instance: &Instance) -> Result<Structure> {
    ensure!(
        instance.removed_constraints().is_empty(),
        "Classification expects the original, untransformed constraints"
    );
    ensure!(
        instance
            .decision_variables()
            .values()
            .all(|v| v.substituted_value().is_none()),
        "Classification does not support substituted variables"
    );
    let mut structure = Structure {
        rows: Vec::with_capacity(instance.constraints().len()),
        variable_rows: instance
            .decision_variables()
            .keys()
            .map(|id| (id.into_inner(), Vec::new()))
            .collect(),
        exactly_one_rows: Vec::new(),
        exactly_one_groups_disjoint: true,
        job_starts: HashMap::new(),
    };
    let mut group_membership: HashMap<u64, usize> = HashMap::new();

    for (id, constraint) in instance.constraints() {
        let constraint_id = id.into_inner();
        ensure!(
            constraint.function.as_linear().is_some(),
            "Constraint {constraint_id}: nonlinear expressions are unsupported"
        );
        let mut rhs = -constraint.function.constant_term();
        ensure!(
            rhs.is_finite(),
            "Constraint {constraint_id}: non-finite constant"
        );

        // OMMX already combines like terms. This accumulator also makes that
        // invariant explicit here; only EXACT zero coefficients are removed.
        let mut coefficients = BTreeMap::<u64, f64>::new();
        for (variable, coefficient) in constraint.function.linear_terms() {
            let value = coefficient.into_inner();
            ensure!(
                value.is_finite(),
                "Constraint {constraint_id}: non-finite coefficient"
            );
            *coefficients.entry(variable.into_inner()).or_default() += value;
        }
        ensure!(
            coefficients.values().all(|a| a.is_finite()),
            "Constraint {constraint_id}: coefficient accumulation overflow"
        );
        let mut terms: Vec<_> = coefficients
            .into_iter()
            .filter(|(_, a)| *a != 0.0)
            .collect();
        let equality = constraint.equality;
        if equality == Equality::EqualToZero && terms.first().is_some_and(|(_, a)| *a < 0.0) {
            for (_, a) in &mut terms {
                *a = -*a;
            }
            rhs = -rhs;
        }

        let mut all_binary = true;
        let mut all_nonnegative = true;
        for &(variable_id, _) in &terms {
            let variable = instance
                .decision_variables()
                .get(&VariableID::from(variable_id))
                .ok_or_else(|| {
                    anyhow::anyhow!("Constraint {constraint_id}: unknown variable {variable_id}")
                })?;
            all_binary &= variable.kind() == Kind::Binary;
            all_nonnegative &= variable.bound().lower() >= 0.0;
        }

        let mut tags = Vec::new();
        if terms.len() == 1
            && rhs == 0.0
            && (equality == Equality::EqualToZero
                || (equality == Equality::LessThanOrEqualToZero
                    && terms[0].1 > 0.0
                    && all_nonnegative))
        {
            tags.push(ConstraintTag::FixedZero);
        }

        // a*sum(x_i) = a is exactly-one for binary variables, even when a != 1.
        // Compare the stored coefficients directly: no division, rounding or
        // tolerance that could incorrectly turn an almost-one-hot row into one.
        if !terms.is_empty()
            && all_binary
            && equality == Equality::EqualToZero
            && terms.iter().all(|(_, a)| *a == rhs)
        {
            tags.push(ConstraintTag::ExactlyOne);
        }
        if !terms.is_empty()
            && all_binary
            && equality == Equality::LessThanOrEqualToZero
            && rhs > 0.0
            && terms.iter().all(|(_, a)| *a == rhs)
        {
            tags.push(ConstraintTag::AtMostOne);
        }
        if !terms.is_empty()
            && all_nonnegative
            && equality == Equality::LessThanOrEqualToZero
            && terms.iter().all(|(_, a)| *a > 0.0)
        {
            tags.push(ConstraintTag::WeightedCapacity);
        }
        if tags.is_empty() {
            tags.push(ConstraintTag::Generic);
        }

        let row_index = structure.rows.len();
        if tags.contains(&ConstraintTag::ExactlyOne) {
            structure.exactly_one_rows.push(row_index);
            for &(variable, _) in &terms {
                let count = group_membership.entry(variable).or_default();
                *count += 1;
                if *count > 1 {
                    structure.exactly_one_groups_disjoint = false;
                }
            }
        }
        for &(variable, _) in &terms {
            structure
                .variable_rows
                .get_mut(&variable)
                .expect("each term's variable was checked above")
                .push(row_index);
        }
        structure.rows.push(ClassifiedRow {
            constraint_id,
            name: constraint.name.clone(),
            subscripts: constraint.subscripts.clone(),
            terms,
            rhs,
            equality,
            tags,
            classification: Classification::default(),
        });
    }
    crate::semantics::annotate(instance, &mut structure);
    Ok(structure)
}

#[cfg(test)]
#[path = "solver_tests/classify_test.rs"]
mod tests;
