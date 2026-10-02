"""Provided LP relaxation helper using highspy. No branch-and-bound is implemented here."""
from dataclasses import dataclass, field
import math

import highspy
import numpy as np
from ommx.v1 import DecisionVariable


@dataclass
class LpResult:
    status: str
    objective: float | None = None
    values: dict[int, float] = field(default_factory=dict)


def checked(status):
    if status != highspy.HighsStatus.kOk:
        raise RuntimeError(f"HiGHS API call failed: {status}")


class LpRelaxation:
    """Build once; solve(bounds, seconds) solves one node's CONTINUOUS relaxation.

    bounds maps original OMMX IDs to (lower, upper), including ALL ancestor restrictions.
    Every call starts from original bounds; sibling nodes cannot inherit each other's bounds.
    Only status='optimal' exposes values/objective. Other statuses MUST NOT be used as bounds.
    """

    def __init__(self, instance):
        raw = instance.raw
        variables, constraints = raw.decision_variables, raw.constraints
        if not variables or raw.removed_constraints:
            raise ValueError("Expected a nonempty, untransformed model")
        if any(v.substituted_value is not None or v.kind not in (
                DecisionVariable.BINARY, DecisionVariable.INTEGER, DecisionVariable.CONTINUOUS)
               for v in variables):
            raise ValueError("Only unsubstituted binary/integer/continuous variables are supported")
        if raw.objective.degree() > 1 or any(c.function.degree() > 1 for c in constraints):
            raise ValueError("LP relaxation requires linear objective and constraints")
        self.ids = [v.id for v in variables]
        self.columns = {id_: col for col, id_ in enumerate(self.ids)}
        self.lower = np.array([v.bound.lower for v in variables], dtype=np.float64)
        self.upper = np.array([v.bound.upper for v in variables], dtype=np.float64)
        self.indices = np.arange(len(variables), dtype=np.int32)
        lp = highspy.HighsLp()
        lp.num_col_, lp.num_row_ = len(variables), len(constraints)
        lp.col_lower_, lp.col_upper_ = self.lower, self.upper
        costs = np.zeros(len(variables))
        for id_, coefficient in raw.objective.linear_terms.items():
            costs[self.columns[id_]] = coefficient
        lp.col_cost_, lp.offset_ = costs, raw.objective.constant_term
        lp.sense_ = highspy.ObjSense.kMinimize if int(raw.sense) == 1 else highspy.ObjSense.kMaximize
        lower, upper, starts, indices, values = [], [], [0], [], []
        for constraint in constraints:
            rhs = -constraint.function.constant_term
            lower.append(rhs if int(constraint.equality) == 1 else -highspy.kHighsInf)
            upper.append(rhs)
            for id_, coefficient in constraint.function.linear_terms.items():
                indices.append(self.columns[id_])
                values.append(coefficient)
            starts.append(len(indices))
        lp.row_lower_, lp.row_upper_ = lower, upper
        lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
        lp.a_matrix_.start_ = starts
        lp.a_matrix_.index_, lp.a_matrix_.value_ = indices, values
        # No integrality vector: HiGHS receives an LP, never the original MIP.
        self.highs = highspy.Highs()
        for option, value in [("output_flag", False), ("threads", 1), ("solver", "simplex"),
                              ("allow_unbounded_or_infeasible", False)]:
            checked(self.highs.setOptionValue(option, value))
        checked(self.highs.passModel(lp))

    def solve(self, bounds: dict[int, tuple[float, float]], seconds: float) -> LpResult:
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("LP time budget must be finite and nonnegative")
        lower, upper = self.lower.copy(), self.upper.copy()
        for id_, (lo, hi) in bounds.items():
            if id_ not in self.columns or math.isnan(lo) or math.isnan(hi):
                raise ValueError("Unknown variable ID or NaN bound")
            col = self.columns[id_]
            lower[col], upper[col] = max(lower[col], lo), min(upper[col], hi)
        if np.any(lower > upper):
            return LpResult("infeasible")  # Contradictory bounds certify this node is empty.
        if seconds == 0:
            return LpResult("limit")
        checked(self.highs.changeColsBounds(len(self.ids), self.indices, lower, upper))
        # HiGHS clocks are cumulative across runs. Give THIS call its own budget.
        checked(self.highs.setOptionValue("time_limit", self.highs.getRunTime() + seconds))
        run_status = self.highs.run()
        if run_status == highspy.HighsStatus.kError:
            raise RuntimeError("HiGHS LP solve failed")
        status = self.highs.getModelStatus()
        model_status = highspy.HighsModelStatus
        if status == model_status.kOptimal:
            solution = self.highs.getSolution()
            if not solution.value_valid:
                raise RuntimeError("Optimal LP has no valid primal solution")
            return LpResult("optimal", self.highs.getObjectiveValue(), dict(zip(self.ids, solution.col_value)))
        if status == model_status.kInfeasible:
            return LpResult("infeasible")
        if status == model_status.kUnbounded:
            return LpResult("unbounded")
        if status == model_status.kUnboundedOrInfeasible:
            return LpResult("unbounded_or_infeasible")
        if status in (model_status.kTimeLimit, model_status.kIterationLimit):
            return LpResult("limit")
        raise RuntimeError(f"LP ended without a usable certificate: {self.highs.modelStatusToString(status)}")
