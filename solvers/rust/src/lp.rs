//! Provided safe LP interface over highs-sys. No branch-and-bound algorithm here.
use anyhow::{Result, bail, ensure};
use highs_sys::*;
use ommx::{Equality, Instance, Kind, Sense, VariableID, v1::State};
use std::{collections::{BTreeMap, BTreeSet, HashMap}, ffi::c_void, ptr};
use crate::{lifted::LiftedModel, search_budget::Deadline};

pub type Bounds = HashMap<u64, (f64, f64)>;

/// A search-local inequality, expressed using original variable IDs. It never
/// changes the OMMX instance and exists only in this LP workspace.
#[derive(Debug, Clone)]
pub(crate) struct LocalRow {
    pub terms: Vec<(u64, f64)>,
    pub upper: f64,
}

/// Actual dimensions sent to HiGHS, after substituting the fixed exterior.
#[derive(Debug, Clone, Copy, Default)]
pub struct ResidualLpSize {
    pub columns: usize,
    pub rows: usize,
    pub nonzeros: usize,
    pub fixed_columns: usize,
    pub constant_rows_removed: usize,
    pub constant_infeasible: bool,
    pub indexed_build: bool,
    pub source_rows_visited: usize,
}

/// Read-only, validated seed data prepared once by restricted reoptimization.
/// Free columns and changed fixed values describe the current neighborhood;
/// every other original variable remains at its seed value.
pub(crate) struct ResidualSeed<'a, 'b> {
    pub lifted: &'a LiftedModel<'b>,
    pub state: &'a State,
    pub activities: &'a [f64],
    pub violated_rows: &'a [usize],
    pub objective: f64,
    pub costs: &'a BTreeMap<u64, f64>,
    pub free_ids: &'a BTreeSet<u64>,
    pub changed_fixed: &'a BTreeMap<u64, f64>,
}

/// Immutable residual matrix for one restricted neighborhood. Only the small
/// search-local rows (e.g. the change radius) are rebuilt between attempts.
/// Every original row is either substituted here or checked as a constant.
pub(crate) struct ResidualModel {
    pub(crate) fixed_values: HashMap<u64, f64>,
    ids: Vec<u64>,
    columns: HashMap<u64, usize>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    costs: Vec<f64>,
    offset: f64,
    sense: HighsInt,
    row_lower: Vec<f64>,
    row_upper: Vec<f64>,
    starts: Vec<HighsInt>,
    indices: Vec<HighsInt>,
    values: Vec<f64>,
    tolerance: f64,
    size: ResidualLpSize,
}

impl ResidualModel {
    pub(crate) fn size(&self) -> ResidualLpSize { self.size }

    pub(crate) fn new(instance: &Instance, fixings: &Bounds, tolerance: f64, deadline: Deadline) -> Result<Self> {
        deadline.check()?;
        let mut work = 0;
        ensure!(tolerance.is_finite() && tolerance >= 0.0, "Invalid residual tolerance");
        let mut model = Self {
            fixed_values: HashMap::new(),
            ids: Vec::new(), columns: HashMap::new(), lower: Vec::new(), upper: Vec::new(),
            costs: Vec::new(), offset: instance.objective().constant_term(),
            sense: if instance.sense() == Sense::Minimize {
                OBJECTIVE_SENSE_MINIMIZE
            } else { OBJECTIVE_SENSE_MAXIMIZE },
            row_lower: Vec::new(), row_upper: Vec::new(), starts: vec![0],
            indices: Vec::new(), values: Vec::new(), tolerance,
            size: ResidualLpSize::default(),
        };
        for (id, variable) in instance.decision_variables() {
            deadline.poll(&mut work)?;
            ensure!(variable.kind() == Kind::Binary && variable.substituted_value().is_none(),
                "Residual search requires unsubstituted binary variables");
            let id = id.into_inner();
            let (lo, hi) = fixings.get(&id).copied().unwrap_or((0.0, 1.0));
            let lo = lo.max(variable.bound().lower()).max(0.0).ceil();
            let hi = hi.min(variable.bound().upper()).min(1.0).floor();
            if lo > hi {
                model.size.constant_infeasible = true;
                // Never submitted or reconstructed: solve() returns infeasible.
                model.fixed_values.insert(id, 0.0);
            } else if lo == hi {
                model.fixed_values.insert(id, lo);
            } else {
                model.columns.insert(id, model.ids.len());
                model.ids.push(id); model.lower.push(lo); model.upper.push(hi);
            }
        }
        model.costs.resize(model.ids.len(), 0.0);
        for (id, coefficient) in instance.objective().linear_terms() {
            deadline.poll(&mut work)?;
            let id = id.into_inner();
            let coefficient = coefficient.into_inner();
            if let Some(&value) = model.fixed_values.get(&id) {
                model.offset += coefficient * value;
            } else {
                model.costs[model.columns[&id]] += coefficient;
            }
        }
        ensure!(model.offset.is_finite() && model.costs.iter().all(|v| v.is_finite()),
            "Residual objective overflow");
        for constraint in instance.constraints().values() {
            deadline.poll(&mut work)?;
            model.size.source_rows_visited += 1;
            let start = model.indices.len();
            let mut rhs = -constraint.function.constant_term();
            for (id, coefficient) in constraint.function.linear_terms() {
                deadline.poll(&mut work)?;
                let id = id.into_inner();
                let coefficient = coefficient.into_inner();
                if let Some(&value) = model.fixed_values.get(&id) {
                    rhs -= coefficient * value;
                } else if coefficient != 0.0 {
                    model.indices.push(HighsInt::try_from(model.columns[&id])?);
                    model.values.push(coefficient);
                }
            }
            ensure!(rhs.is_finite(), "Residual row bound overflow");
            let equality = constraint.equality == Equality::EqualToZero;
            if start == model.indices.len() {
                model.size.constant_rows_removed += 1;
                model.size.constant_infeasible |= if equality {
                    rhs.abs() > tolerance
                } else { rhs < -tolerance };
            } else {
                model.row_lower.push(if equality { rhs } else { f64::NEG_INFINITY });
                model.row_upper.push(rhs);
                model.starts.push(HighsInt::try_from(model.indices.len())?);
            }
        }
        model.size.columns = model.ids.len();
        model.size.fixed_columns = model.fixed_values.len();
        model.size.rows = model.row_upper.len();
        model.size.nonzeros = model.indices.len();
        deadline.check()?;
        Ok(model)
    }

    /// Build from sparse free-column incidence and seed row activities. No pass
    /// over all original variables, objective terms or constraints per width.
    /// Copying the exterior map remains linear in its size, but is cancellable.
    pub(crate) fn from_seed(
        instance: &Instance, fixings: &Bounds, seed: &ResidualSeed<'_, '_>,
        tolerance: f64, deadline: Deadline,
    ) -> Result<Self> {
        deadline.check()?;
        ensure!(tolerance.is_finite() && tolerance >= 0.0, "Invalid residual tolerance");
        let rows = &seed.lifted.structure().rows;
        ensure!(seed.activities.len() == rows.len(), "Incomplete residual seed activities");
        let mut model = Self {
            fixed_values: HashMap::with_capacity(fixings.len()), ids: Vec::new(), columns: HashMap::new(),
            lower: Vec::new(), upper: Vec::new(), costs: Vec::new(), offset: seed.objective,
            sense: if instance.sense() == Sense::Minimize {
                OBJECTIVE_SENSE_MINIMIZE
            } else { OBJECTIVE_SENSE_MAXIMIZE },
            row_lower: Vec::new(), row_upper: Vec::new(), starts: vec![0],
            indices: Vec::new(), values: Vec::new(), tolerance,
            size: ResidualLpSize { indexed_build: true, ..Default::default() },
        };
        let mut work = 0;
        for (&id, &(value, _)) in fixings {
            deadline.poll(&mut work)?;
            model.fixed_values.insert(id, value);
        }
        // row -> correction to rhs - seed_activity, sparse free-column terms.
        let mut touched = BTreeMap::<usize, (f64, Vec<(usize, f64)>)>::new();
        for &id in seed.free_ids {
            deadline.poll(&mut work)?;
            ensure!(!fixings.contains_key(&id), "Free residual column is also fixed");
            let variable = instance.decision_variables().get(&VariableID::from(id))
                .ok_or_else(|| anyhow::anyhow!("Unknown residual column {id}"))?;
            let lo = variable.bound().lower().max(0.0).ceil();
            let hi = variable.bound().upper().min(1.0).floor();
            if lo > hi {
                model.size.constant_infeasible = true; model.fixed_values.insert(id, 0.0);
                continue;
            }
            if lo == hi {
                // The validated binary seed already obeys this original bound.
                ensure!(seed.state.entries[&id] == lo, "Residual seed violates a fixed original bound");
                model.fixed_values.insert(id, lo);
                continue;
            }
            let col = model.ids.len();
            model.ids.push(id); model.columns.insert(id, col);
            model.lower.push(lo); model.upper.push(hi);
            let cost = seed.costs.get(&id).copied().unwrap_or(0.0);
            model.costs.push(cost); model.offset -= cost * seed.state.entries[&id];
            for effect in &seed.lifted.candidate_effects(id)
                .ok_or_else(|| anyhow::anyhow!("Missing residual incidence for {id}"))?.row_effects {
                deadline.poll(&mut work)?;
                if effect.coefficient == 0.0 { continue; }
                let row = touched.entry(effect.row_index).or_default();
                row.0 += effect.coefficient * seed.state.entries[&id];
                row.1.push((col, effect.coefficient));
            }
        }
        for (&id, &value) in seed.changed_fixed {
            deadline.poll(&mut work)?;
            ensure!(model.fixed_values.get(&id) == Some(&value), "Inconsistent changed fixed value");
            let delta = value - seed.state.entries[&id];
            model.offset += seed.costs.get(&id).copied().unwrap_or(0.0) * delta;
            for effect in &seed.lifted.candidate_effects(id)
                .ok_or_else(|| anyhow::anyhow!("Missing residual incidence for {id}"))?.row_effects {
                deadline.poll(&mut work)?;
                if effect.coefficient != 0.0 {
                    touched.entry(effect.row_index).or_default().0 -= effect.coefficient * delta;
                }
            }
        }
        ensure!(model.ids.len() + model.fixed_values.len() == instance.decision_variables().len(),
            "Incomplete residual column partition");
        // Untouched rows retain exactly their seed activity. Previously violated
        // ones must not vanish just because they have no free-column incidence.
        for &r in seed.violated_rows {
            deadline.poll(&mut work)?;
            if !touched.contains_key(&r) { model.size.constant_infeasible = true; }
        }
        model.size.source_rows_visited = touched.len();
        for (r, (correction, terms)) in touched {
            deadline.poll(&mut work)?;
            let row = &rows[r];
            let rhs = row.rhs - seed.activities[r] + correction;
            ensure!(rhs.is_finite(), "Residual row bound overflow");
            let equality = row.equality == Equality::EqualToZero;
            if terms.is_empty() {
                model.size.constant_infeasible |= if equality { rhs.abs() > tolerance } else { rhs < -tolerance };
                continue;
            }
            model.row_lower.push(if equality { rhs } else { f64::NEG_INFINITY });
            model.row_upper.push(rhs);
            for (col, a) in terms {
                deadline.poll(&mut work)?;
                model.indices.push(HighsInt::try_from(col)?); model.values.push(a);
            }
            model.starts.push(HighsInt::try_from(model.indices.len())?);
        }
        ensure!(model.offset.is_finite(), "Residual objective overflow");
        model.size.columns = model.ids.len(); model.size.fixed_columns = model.fixed_values.len();
        model.size.rows = model.row_upper.len(); model.size.nonzeros = model.indices.len();
        model.size.constant_rows_removed = rows.len() - model.size.rows;
        deadline.check()?;
        Ok(model)
    }

    pub(crate) fn relaxation(&self, local_rows: &[LocalRow], deadline: Deadline) -> Result<LpRelaxation> {
        deadline.check()?;
        let mut work = 0;
        let mut row_lower = self.row_lower.clone();
        let mut row_upper = self.row_upper.clone();
        let mut starts = self.starts.clone();
        let mut indices = self.indices.clone();
        let mut values = self.values.clone();
        let mut size = self.size;
        for row in local_rows {
            deadline.poll(&mut work)?;
            let start = indices.len();
            let mut rhs = row.upper;
            ensure!(rhs.is_finite(), "Non-finite local row bound");
            for &(id, coefficient) in &row.terms {
                deadline.poll(&mut work)?;
                ensure!(coefficient.is_finite(), "Non-finite local row coefficient");
                if let Some(&value) = self.fixed_values.get(&id) {
                    rhs -= coefficient * value;
                } else {
                    let col = self.columns.get(&id)
                        .ok_or_else(|| anyhow::anyhow!("Unknown local-row variable {id}"))?;
                    if coefficient != 0.0 {
                        indices.push(HighsInt::try_from(*col)?); values.push(coefficient);
                    }
                }
            }
            ensure!(rhs.is_finite(), "Residual local row overflow");
            if start == indices.len() {
                size.constant_rows_removed += 1;
                size.constant_infeasible |= rhs < -self.tolerance;
            } else {
                row_lower.push(f64::NEG_INFINITY); row_upper.push(rhs);
                starts.push(HighsInt::try_from(indices.len())?);
            }
        }
        size.rows = row_upper.len(); size.nonzeros = indices.len();
        deadline.check()?;
        LpRelaxation::from_sparse(
            self.ids.clone(), self.columns.clone(), self.lower.clone(), self.upper.clone(),
            &self.costs, self.sense, self.offset, &row_lower, &row_upper,
            &starts, &indices, &values, Some(size),
        )
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum LpStatus {
    Optimal,
    Infeasible,
    Unbounded,
    UnboundedOrInfeasible,
    Limit,
}

#[derive(Debug)]
pub struct LpResult {
    pub status: LpStatus,
    /// Present ONLY when the LP is optimal; do not use an unfinished primal value as a bound.
    pub objective: Option<f64>,
    pub values: HashMap<u64, f64>,
}

impl LpResult {
    fn without_solution(status: LpStatus) -> Self {
        Self {
            status,
            objective: None,
            values: HashMap::new(),
        }
    }
}

fn checked(status: HighsInt) -> Result<()> {
    ensure!(status == STATUS_OK, "HiGHS API failed with status {status}");
    Ok(())
}

/// Construct once. Each solve() receives ALL root-to-node restrictions, by original ID.
/// Unspecified bounds revert to the original model; siblings never leak restrictions.
pub struct LpRelaxation {
    handle: *mut c_void,
    ids: Vec<u64>,
    columns: HashMap<u64, usize>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    indices: Vec<HighsInt>,
    offset: f64,
    residual_size: Option<ResidualLpSize>,
}

impl Drop for LpRelaxation {
    fn drop(&mut self) {
        // SAFETY: this object uniquely owns a non-null handle returned by Highs_create.
        unsafe {
            if !self.handle.is_null() { Highs_destroy(self.handle); }
        }
    }
}

impl LpRelaxation {
    pub fn new(instance: &Instance) -> Result<Self> {
        Self::new_with_local_rows(instance, &[])
    }

    pub(crate) fn new_with_local_rows(instance: &Instance, local_rows: &[LocalRow]) -> Result<Self> {
        let variables = instance.decision_variables();
        ensure!(
            !variables.is_empty() && instance.removed_constraints().is_empty(),
            "Expected a nonempty untransformed model"
        );
        ensure!(
            variables.values().all(|v| matches!(
                v.kind(),
                Kind::Binary | Kind::Integer | Kind::Continuous
            ) && v.substituted_value().is_none()),
            "Unsupported variable kind or substituted variable"
        );
        ensure!(
            instance.objective().as_linear().is_some()
                && instance
                    .constraints()
                    .values()
                    .all(|c| c.function.as_linear().is_some()),
            "LP helper requires linear equations"
        );
        let ids: Vec<_> = variables.keys().map(|id| id.into_inner()).collect();
        let columns: HashMap<_, _> = ids.iter().enumerate().map(|(col, id)| (*id, col)).collect();
        let lower: Vec<_> = variables.values().map(|v| v.bound().lower()).collect();
        let upper: Vec<_> = variables.values().map(|v| v.bound().upper()).collect();
        let mut costs = vec![0.0; ids.len()];
        for (id, coefficient) in instance.objective().linear_terms() {
            costs[columns[&id.into_inner()]] = coefficient.into_inner();
        }
        let (mut row_lower, mut row_upper, mut starts, mut indices, mut values) =
            (vec![], vec![], vec![0], vec![], vec![]);
        for constraint in instance.constraints().values() {
            let rhs = -constraint.function.constant_term();
            row_lower.push(if constraint.equality == Equality::EqualToZero {
                rhs
            } else {
                f64::NEG_INFINITY
            });
            row_upper.push(rhs);
            for (id, coefficient) in constraint.function.linear_terms() {
                indices.push(HighsInt::try_from(columns[&id.into_inner()])?);
                values.push(coefficient.into_inner());
            }
            starts.push(HighsInt::try_from(indices.len())?);
        }
        for row in local_rows {
            ensure!(row.upper.is_finite(), "Non-finite local row bound");
            row_lower.push(f64::NEG_INFINITY);
            row_upper.push(row.upper);
            for &(id, coefficient) in &row.terms {
                ensure!(coefficient.is_finite(), "Non-finite local row coefficient");
                let col = columns.get(&id)
                    .ok_or_else(|| anyhow::anyhow!("Unknown local-row variable {id}"))?;
                indices.push(HighsInt::try_from(*col)?);
                values.push(coefficient);
            }
            starts.push(HighsInt::try_from(indices.len())?);
        }
        let sense = if instance.sense() == Sense::Minimize {
            OBJECTIVE_SENSE_MINIMIZE
        } else { OBJECTIVE_SENSE_MAXIMIZE };
        Self::from_sparse(ids, columns, lower, upper, &costs, sense,
            instance.objective().constant_term(), &row_lower, &row_upper,
            &starts, &indices, &values, None)
    }

    fn from_sparse(
        ids: Vec<u64>, columns: HashMap<u64, usize>, lower: Vec<f64>, upper: Vec<f64>,
        costs: &[f64], sense: HighsInt, offset: f64, row_lower: &[f64], row_upper: &[f64],
        starts: &[HighsInt], indices: &[HighsInt], values: &[f64],
        residual_size: Option<ResidualLpSize>,
    ) -> Result<Self> {
        let n = HighsInt::try_from(ids.len())?;
        let m = HighsInt::try_from(row_upper.len())?;
        let nnz = HighsInt::try_from(indices.len())?;
        let trivial = ids.is_empty() || residual_size.is_some_and(|s| s.constant_infeasible);
        // A zero-column model is evaluated explicitly; never ask HiGHS to
        // interpret its empty-model status as an optimality certificate.
        let handle = if trivial { ptr::null_mut() } else { unsafe { Highs_create() } };
        ensure!(trivial || !handle.is_null(), "Could not allocate HiGHS");
        let solver = Self {
            handle, ids, columns, lower, upper, indices: (0..n).collect(), offset, residual_size,
        };
        if trivial { return Ok(solver); }
        // HiGHS copies the matrix before these borrowed slices are released.
        unsafe {
            checked(Highs_setBoolOptionValue(handle, c"output_flag".as_ptr(), 0))?;
            checked(Highs_setIntOptionValue(handle, c"threads".as_ptr(), 1))?;
            checked(Highs_setStringOptionValue(handle, c"solver".as_ptr(), c"simplex".as_ptr()))?;
            checked(Highs_setBoolOptionValue(handle, c"allow_unbounded_or_infeasible".as_ptr(), 0))?;
            // LP only: no integrality argument or built-in MIP search.
            checked(Highs_passLp(
                handle, n, m, nnz, MATRIX_FORMAT_ROW_WISE, sense, offset, costs.as_ptr(),
                solver.lower.as_ptr(), solver.upper.as_ptr(), row_lower.as_ptr(),
                row_upper.as_ptr(), starts.as_ptr(), indices.as_ptr(), values.as_ptr(),
            ))?;
        }
        Ok(solver)
    }

    pub(crate) fn residual_size(&self) -> Option<ResidualLpSize> { self.residual_size }

    pub fn solve(&mut self, bounds: &Bounds, seconds: f64) -> Result<LpResult> {
        ensure!(
            seconds.is_finite() && seconds >= 0.0,
            "LP time budget must be finite and nonnegative"
        );
        if self.residual_size.is_some_and(|s| s.constant_infeasible) {
            return Ok(LpResult::without_solution(LpStatus::Infeasible));
        }
        let (mut lower, mut upper) = (self.lower.clone(), self.upper.clone());
        for (id, (lo, hi)) in bounds {
            let col = *self
                .columns
                .get(id)
                .ok_or_else(|| anyhow::anyhow!("Unknown variable ID {id}"))?;
            ensure!(!lo.is_nan() && !hi.is_nan(), "NaN bound");
            lower[col] = lower[col].max(*lo);
            upper[col] = upper[col].min(*hi);
        }
        if lower.iter().zip(&upper).any(|(lo, hi)| lo > hi) {
            return Ok(LpResult::without_solution(LpStatus::Infeasible));
        }
        if seconds == 0.0 {
            return Ok(LpResult::without_solution(LpStatus::Limit));
        }
        if self.ids.is_empty() {
            return Ok(LpResult {
                status: LpStatus::Optimal, objective: Some(self.offset), values: HashMap::new(),
            });
        }
        // SAFETY: self owns the live handle; bounds/indices have one entry per column.
        // getSolution writes only col_value, whose allocation has exactly num_col entries.
        unsafe {
            checked(Highs_changeColsBoundsBySet(
                self.handle,
                HighsInt::try_from(self.ids.len())?,
                self.indices.as_ptr(),
                lower.as_ptr(),
                upper.as_ptr(),
            ))?;
            checked(Highs_zeroAllClocks(self.handle))?;
            checked(Highs_setDoubleOptionValue(
                self.handle,
                c"time_limit".as_ptr(),
                seconds,
            ))?;
            ensure!(
                Highs_run(self.handle) != STATUS_ERROR,
                "HiGHS LP solve failed"
            );
            let status = Highs_getModelStatus(self.handle);
            match status {
                MODEL_STATUS_OPTIMAL => {
                    let mut values = vec![0.0; self.ids.len()];
                    checked(Highs_getSolution(
                        self.handle,
                        values.as_mut_ptr(),
                        ptr::null_mut(),
                        ptr::null_mut(),
                        ptr::null_mut(),
                    ))?;
                    Ok(LpResult {
                        status: LpStatus::Optimal,
                        objective: Some(Highs_getObjectiveValue(self.handle)),
                        values: self.ids.iter().copied().zip(values).collect(),
                    })
                }
                MODEL_STATUS_INFEASIBLE => Ok(LpResult::without_solution(LpStatus::Infeasible)),
                MODEL_STATUS_UNBOUNDED => Ok(LpResult::without_solution(LpStatus::Unbounded)),
                MODEL_STATUS_UNBOUNDED_OR_INFEASIBLE => {
                    Ok(LpResult::without_solution(LpStatus::UnboundedOrInfeasible))
                }
                MODEL_STATUS_REACHED_TIME_LIMIT | MODEL_STATUS_REACHED_ITERATION_LIMIT => {
                    Ok(LpResult::without_solution(LpStatus::Limit))
                }
                _ => bail!("LP ended without a usable certificate: model status {status}"),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ommx::{Constraint, ConstraintID, DecisionVariable, Function, VariableID, coeff, linear};
    use std::collections::BTreeMap;

    #[test]
    fn fractional_relaxation_statuses_and_sibling_bounds() -> Result<()> {
        for sense in [Sense::Minimize, Sense::Maximize] {
            let x = VariableID::from(17);
            let y = VariableID::from(105);
            let sign = if sense == Sense::Minimize { 1.0 } else { -1.0 };
            let instance = Instance::new(
                sense,
                Function::from(coeff!(sign) * (linear!(17) + linear!(105)) + coeff!(3.0)),
                BTreeMap::from([
                    (x, DecisionVariable::binary(x)),
                    (y, DecisionVariable::binary(y)),
                ]),
                BTreeMap::from([(
                    ConstraintID::from(0),
                    Constraint::less_than_or_equal_to_zero(
                        ConstraintID::from(0),
                        Function::from(-linear!(17) - linear!(105) + coeff!(1.5)),
                    ),
                )]),
            )?;
            let mut lp = LpRelaxation::new(&instance)?;
            let root = lp.solve(&Bounds::new(), 2.0)?;
            assert_eq!(root.status, LpStatus::Optimal);
            assert!((root.objective.unwrap() - (3.0 + sign * 1.5)).abs() < 1e-6);
            assert!(root.values.values().any(|v| *v > 1e-6 && *v < 1.0 - 1e-6));
            assert_eq!(
                lp.solve(&Bounds::from([(17, (0.0, 0.0))]), 2.0)?.status,
                LpStatus::Infeasible
            );
            // Preserve the ancestor's x=1 while branching on the remaining fractional y.
            let parent_bounds = Bounds::from([(17, (1.0, 1.0))]);
            let parent = lp.solve(&parent_bounds, 2.0)?;
            assert_eq!(parent.status, LpStatus::Optimal);
            assert_eq!(parent.values, HashMap::from([(17, 1.0), (105, 0.5)]));
            let mut left_bounds = parent_bounds.clone();
            left_bounds.insert(105, (0.0, 0.0));
            assert_eq!(lp.solve(&left_bounds, 2.0)?.status, LpStatus::Infeasible);
            let mut right_bounds = parent_bounds.clone();
            right_bounds.insert(105, (1.0, 1.0));
            let fixed = lp.solve(&right_bounds, 2.0)?;
            assert_eq!(fixed.status, LpStatus::Optimal);
            assert!((fixed.objective.unwrap() - (3.0 + sign * 2.0)).abs() < 1e-6);
            assert_eq!(fixed.values, HashMap::from([(17, 1.0), (105, 1.0)]));
            assert_eq!(parent_bounds, Bounds::from([(17, (1.0, 1.0))]));
            assert_eq!(lp.solve(&parent_bounds, 2.0)?.values, parent.values);
            assert!(
                (lp.solve(&Bounds::new(), 2.0)?.objective.unwrap() - root.objective.unwrap()).abs()
                    < 1e-6
            );
            assert_eq!(
                lp.solve(&Bounds::from([(17, (2.0, 3.0))]), 2.0)?.status,
                LpStatus::Infeasible
            );
            let stopped = lp.solve(&Bounds::new(), 0.0)?;
            assert_eq!(stopped.status, LpStatus::Limit);
            assert!(stopped.objective.is_none() && stopped.values.is_empty());
            assert!(lp.solve(&Bounds::from([(999, (0.0, 1.0))]), 2.0).is_err());
            assert!(
                lp.solve(&Bounds::from([(17, (f64::NAN, 1.0))]), 2.0)
                    .is_err()
            );
        }
        Ok(())
    }

    #[test]
    fn unbounded_lp_has_no_pruning_bound() -> Result<()> {
        let x = VariableID::from(17);
        let instance = Instance::new(
            Sense::Minimize,
            Function::from(-linear!(17)),
            BTreeMap::from([(x, DecisionVariable::continuous(x))]),
            BTreeMap::new(),
        )?;
        let result = LpRelaxation::new(&instance)?.solve(&Bounds::new(), 2.0)?;
        assert_eq!(result.status, LpStatus::Unbounded);
        assert!(result.objective.is_none() && result.values.is_empty());
        Ok(())
    }
}
