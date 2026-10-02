"""LP support checks, not an implementation of the branch-and-bound exercise."""
import math
import pytest
from ommx.v1 import DecisionVariable, Instance
from maintenance_test.lp import LpRelaxation


def fractional_instance(sense=Instance.MINIMIZE):
    x, y = DecisionVariable.binary(17), DecisionVariable.binary(105)
    objective = x + y + 3 if sense == Instance.MINIMIZE else -x - y + 3
    return Instance.from_components(decision_variables=[x, y], objective=objective,
                                    constraints=[x + y >= 1.5], sense=sense)


@pytest.mark.parametrize("sense, objective", [(Instance.MINIMIZE, 4.5), (Instance.MAXIMIZE, 1.5)])
def test_fractional_lp_and_bounds_are_reset_between_nodes(sense, objective):
    lp = LpRelaxation(fractional_instance(sense))
    root = lp.solve({}, 2)
    assert root.status == "optimal" and root.objective == pytest.approx(objective)
    assert set(root.values) == {17, 105}
    assert any(1e-6 < v < 1 - 1e-6 for v in root.values.values()), "Must be LP, not HiGHS MIP"
    assert lp.solve({17: (0, 0)}, 2).status == "infeasible"
    # Preserve the ancestor's x=1 while branching on the remaining fractional y.
    parent_bounds = {17: (1, 1)}
    parent = lp.solve(parent_bounds, 2)
    assert parent.status == "optimal" and parent.values == {17: 1, 105: 0.5}
    left_bounds = parent_bounds.copy()
    left_bounds[105] = (0, 0)
    assert lp.solve(left_bounds, 2).status == "infeasible"
    right_bounds = parent_bounds.copy()
    right_bounds[105] = (1, 1)
    fixed = lp.solve(right_bounds, 2)
    assert fixed.status == "optimal" and fixed.values == {17: 1, 105: 1}
    assert fixed.objective == pytest.approx(5 if sense == Instance.MINIMIZE else 1)
    assert parent_bounds == {17: (1, 1)}
    assert lp.solve(parent_bounds, 2).values == parent.values, "Child fixes must not persist in the parent"
    assert lp.solve({}, 2).objective == pytest.approx(objective), "A sibling must not inherit old bounds"
    # Branch bounds cannot relax the original binary upper bound of 1.
    assert lp.solve({17: (2, 3)}, 2).status == "infeasible"
    stopped = lp.solve({}, 0)
    assert stopped.status == "limit" and stopped.objective is None and not stopped.values
    for bounds in [{999: (0, 1)}, {17: (math.nan, 1)}]:
        with pytest.raises(ValueError):
            lp.solve(bounds, 2)


def test_unbounded_lp_has_no_pruning_bound():
    x = DecisionVariable.continuous(17, lower=0, upper=float("inf"))
    instance = Instance.from_components(decision_variables=[x], objective=-x,
                                       constraints=[], sense=Instance.MINIMIZE)
    result = LpRelaxation(instance).solve({}, 2)
    assert result.status == "unbounded" and result.objective is None and not result.values
