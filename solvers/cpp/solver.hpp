#pragma once
// EDIT THIS FILE: implement your optimization algorithm in solve().
// Loading, printing, validation and saving are provided outside this file.
#include "model.hpp"
#include "lp.hpp" // Provided LP module, ready to use inside solve() below.
#include <iostream>
#include <map>

// Return your best assignment within time_limit seconds; seed controls randomness.
// Model access (see the assignment page in Notion and the notebook for the original equations):
//   instance.variables: identity.id/name/subscripts, kind, lower and upper bounds.
//   instance.objective: constant + sum(coefficient * x[id]) over terms (id, coefficient).
//   instance.constraints: identity, equality and function (same form as objective).
//   constraint.equality: 1 means f(x) == 0; 2 means f(x) <= 0.
//   instance.sense: 1 = minimize; 2 = maximize.
// Name "x" and subscripts {j, t} mean order j starts in window t.
inline std::map<std::uint64_t, double> solve(
    const Instance& instance, double time_limit, std::uint64_t seed) {
    // Initialize a complete assignment. IDs are identifiers, NOT array positions.
    std::map<std::uint64_t, double> values;
    for (const auto& variable : instance.variables) values[variable.identity.id] = 0.0;

    // ===== YOUR ALGORITHM STARTS HERE =====
    // LP call examples (uncomment/adapt inside your algorithm):
    // Bounds maps original OMMX variable IDs to (lower, upper).
    // Equal bounds fix a variable: {0.0, 0.0} fixes 0; {1.0, 1.0} fixes 1.
    // LpRelaxation lp(instance);                   // Build ONCE, outside your node loop.
    // Bounds parent_bounds;                       // Root; later use the stored node bounds.
    // auto parent = lp.solve(parent_bounds, remaining_seconds);
    // After an optimal LP, choose a fractional binary variable's ID from parent.values.
    // auto left_bounds = parent_bounds;           // Copy ALL ancestor restrictions.
    // left_bounds[variable_id] = {0.0, 0.0};       // New restriction: x[variable_id] = 0.
    // auto left = lp.solve(left_bounds, remaining_seconds);
    // auto right_bounds = parent_bounds;          // Copy the PARENT, not the left child.
    // right_bounds[variable_id] = {1.0, 1.0};      // New restriction: x[variable_id] = 1.
    // auto right = lp.solve(right_bounds, remaining_seconds);
    // Each call resets unspecified variables to their ORIGINAL bounds; branches do not leak.
    // To fix several variables, add each ID and its {value, value} pair to the same map.
    // Recompute remaining_seconds from your overall time budget BEFORE EACH LP call.
    // Only status="optimal" has objective and values keyed by original IDs.
    // Other statuses: "infeasible", "unbounded", "unbounded_or_infeasible", "limit".
    //
    // Implement node selection, branching, incumbent updates and valid pruning here.
    // Track your time budget; a time-limited LP cannot justify discarding a node.
    // Use HiGHS for LP relaxations, not for its built-in MIP search.
    // Store your best INTEGER assignment in values, including every original ID.
    //
    // Mapping a schedule start[j] back to x[j,t], once YOUR algorithm found start:
    // for (const auto& variable : instance.variables) {
    //     const auto j = variable.identity.subscripts[0];
    //     const auto t = variable.identity.subscripts[1];
    //     values[variable.identity.id] = (start[j] == t ? 1.0 : 0.0);
    // }
    //
    // Debugging: std::cerr << "...\n" prints to the terminal after solve() returns.
    // TODO: replace the all-zero dummy with your algorithm; respect time_limit and seed.
    (void)time_limit;
    (void)seed; // Remove these two lines when your algorithm uses these inputs.
    // ===== YOUR ALGORITHM ENDS HERE =====

    return values; // The runner creates the OMMX State and evaluates feasibility.
}
