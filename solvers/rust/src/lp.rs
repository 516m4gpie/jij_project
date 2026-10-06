//! Provided safe LP interface over highs-sys. No branch-and-bound algorithm here.
use anyhow::{Result, bail, ensure};
use highs_sys::*;
use ommx::{Equality, Instance, Kind, Sense};
use std::{collections::HashMap, ffi::c_void, ptr};

pub type Bounds = HashMap<u64, (f64, f64)>;

/// A search-local inequality, expressed using original variable IDs. It never
/// changes the OMMX instance and exists only in this LP workspace.
#[derive(Debug, Clone)]
pub(crate) struct LocalRow {
    pub terms: Vec<(u64, f64)>,
    pub upper: f64,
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
}

impl Drop for LpRelaxation {
    fn drop(&mut self) {
        // SAFETY: this object uniquely owns a non-null handle returned by Highs_create.
        unsafe {
            Highs_destroy(self.handle);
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
        let n = HighsInt::try_from(ids.len())?;
        let m = HighsInt::try_from(instance.constraints().len() + local_rows.len())?;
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
        let nnz = HighsInt::try_from(indices.len())?;
        let sense = if instance.sense() == Sense::Minimize {
            OBJECTIVE_SENSE_MINIMIZE
        } else {
            OBJECTIVE_SENSE_MAXIMIZE
        };
        // SAFETY: no arguments; check allocation before constructing the owning object.
        let handle = unsafe { Highs_create() };
        ensure!(!handle.is_null(), "Could not allocate HiGHS");
        let solver = Self {
            handle,
            ids,
            columns,
            lower,
            upper,
            indices: (0..n).collect(),
        };
        // SAFETY: the handle is live, C strings are terminated and arrays have the
        // dimensions passed to HiGHS. HiGHS copies the model before these vectors drop.
        unsafe {
            checked(Highs_setBoolOptionValue(handle, c"output_flag".as_ptr(), 0))?;
            checked(Highs_setIntOptionValue(handle, c"threads".as_ptr(), 1))?;
            checked(Highs_setStringOptionValue(
                handle,
                c"solver".as_ptr(),
                c"simplex".as_ptr(),
            ))?;
            checked(Highs_setBoolOptionValue(
                handle,
                c"allow_unbounded_or_infeasible".as_ptr(),
                0,
            ))?;
            // passLp has no integrality argument: this can never invoke HiGHS MIP search.
            checked(Highs_passLp(
                handle,
                n,
                m,
                nnz,
                MATRIX_FORMAT_ROW_WISE,
                sense,
                instance.objective().constant_term(),
                costs.as_ptr(),
                solver.lower.as_ptr(),
                solver.upper.as_ptr(),
                row_lower.as_ptr(),
                row_upper.as_ptr(),
                starts.as_ptr(),
                indices.as_ptr(),
                values.as_ptr(),
            ))?;
        }
        Ok(solver)
    }

    pub fn solve(&mut self, bounds: &Bounds, seconds: f64) -> Result<LpResult> {
        ensure!(
            seconds.is_finite() && seconds >= 0.0,
            "LP time budget must be finite and nonnegative"
        );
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
