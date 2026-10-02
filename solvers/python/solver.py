"""EDIT THIS FILE: implement your optimization algorithm in solve().

The runner already loads the model, prints a preview, evaluates your answer and
saves it. You only need to return a value for each original decision variable.
"""
from ommx.v1 import Instance, State


def solve(instance: Instance, time_limit: float, seed: int) -> State:
    """Return your best assignment within time_limit seconds; seed controls randomness.

    Model access (the original equations are in the assignment page in Notion and the notebook):
      instance.raw.decision_variables : variables with id, name, subscripts, bound
      instance.raw.objective         : constant_term and linear_terms {id: coefficient}
      instance.raw.sense             : 1 means minimize; 2 means maximize
      instance.raw.constraints       : each has name, subscripts, equality, function
      constraint.function            : constant_term and linear_terms {id: coefficient}
      constraint.equality            : 1 means f(x) == 0; 2 means f(x) <= 0

    For these datasets, name='x' and subscripts=[j, t] mean order j starts in window t.
    IDs are identifiers, NOT positions in an array. Bounds are [0, 1].
    """
    # The provided LP module is ready to use in your algorithm below.
    from maintenance_test.lp import LpRelaxation

    # Initialize a complete assignment. Change these values in your search.
    values = {v.id: 0.0 for v in instance.raw.decision_variables}

    # ===== YOUR ALGORITHM STARTS HERE =====
    # LP call examples (uncomment/adapt inside your algorithm):
    # Bounds maps original OMMX variable IDs to (lower, upper).
    # Equal bounds fix a variable: (0.0, 0.0) fixes 0; (1.0, 1.0) fixes 1.
    # lp = LpRelaxation(instance)                  # Build ONCE, outside your node loop.
    # parent_bounds = {}                          # Root; later use the stored node bounds.
    # parent = lp.solve(parent_bounds, remaining_seconds)
    # After an optimal LP, choose a fractional binary variable's ID from parent.values.
    # left_bounds = parent_bounds.copy()          # Keep ALL ancestor restrictions.
    # left_bounds[variable_id] = (0.0, 0.0)        # New restriction: x[variable_id] = 0.
    # left = lp.solve(left_bounds, remaining_seconds)
    # right_bounds = parent_bounds.copy()         # Copy the PARENT, not the left child.
    # right_bounds[variable_id] = (1.0, 1.0)       # New restriction: x[variable_id] = 1.
    # right = lp.solve(right_bounds, remaining_seconds)
    # Each call resets unspecified variables to their ORIGINAL bounds; branches do not leak.
    # To fix several variables, add each ID and its (value, value) pair to the same dictionary.
    # Recompute remaining_seconds from your overall time budget BEFORE EACH LP call.
    # Only status='optimal' exposes objective and values (original variable IDs).
    # Other statuses: 'infeasible', 'unbounded', 'unbounded_or_infeasible', 'limit'.
    #
    # Implement node selection, branching, incumbent updates and valid pruning here.
    # Track your time budget; a time-limited LP cannot justify discarding a node.
    # Use HiGHS for LP relaxations, not for its built-in MIP search.
    # Store your best INTEGER assignment in values, including every original ID.
    #
    # Mapping a schedule start[j] back to x[j,t], once YOUR algorithm found start:
    # for v in instance.raw.decision_variables:
    #     j, t = v.subscripts
    #     values[v.id] = float(start[j] == t)
    #
    # Debugging: print(...) is displayed in the terminal by the runner.
    # Full OMMX evaluation is also available: instance.evaluate(State(entries=values)).
    # Use it to check candidates, but consider its full-model cost inside a search loop.
    # TODO: replace the all-zero dummy with your algorithm; respect time_limit and seed.
    # ===== YOUR ALGORITHM ENDS HERE =====

    return State(entries=values)  # The runner evaluates feasibility; do not set it yourself.
