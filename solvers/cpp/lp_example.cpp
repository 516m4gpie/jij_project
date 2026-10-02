// Run this provided example to check your LP installation. It does NOT solve the B&B task.
#include "lp.hpp"
#include <iostream>
#include <source_location>

void require(bool ok, const std::source_location where = std::source_location::current()) {
    if (!ok) throw std::runtime_error("LP example check failed at line " + std::to_string(where.line()));
}
int main() {
    // Tiny, hand-checkable unit case: binary x+y >= 1.5, minimize 3+x+y.
    // The LP optimum is 4.5; the integer optimum is 5. IDs need not be contiguous.
    Instance instance{1, {{{17, "x", {}}, 1, 0, 1}, {{105, "y", {}}, 1, 0, 1}},
                      {3, {{17, 1}, {105, 1}}}, {{{0, "demand", {}}, 2, {1.5, {{17, -1}, {105, -1}}}}}};
    for (unsigned sense : {1u, 2u}) {
        instance.sense = sense;
        for (auto& term : instance.objective.terms) term.second = sense == 1 ? 1 : -1;
        LpRelaxation lp(instance);
        auto root = lp.solve({}, 2);
        require(root.status == "optimal" && std::abs(*root.objective - (sense == 1 ? 4.5 : 1.5)) < 1e-6);
        require(std::abs(root.values.at(17) - 0.5) < 1e-6 || std::abs(root.values.at(105) - 0.5) < 1e-6);
        std::cout << "LP root: optimal, objective=" << *root.objective << ", x=" << root.values.at(17) << ", y=" << root.values.at(105) << '\n';
        require(lp.solve({{17, {0, 0}}}, 2).status == "infeasible");
        // Preserve the ancestor's x=1 while branching on the remaining fractional y.
        Bounds parent_bounds{{17, {1, 1}}};
        auto parent = lp.solve(parent_bounds, 2);
        require(parent.status == "optimal" && parent.values.at(17) == 1 && parent.values.at(105) == 0.5);
        auto left_bounds = parent_bounds;
        left_bounds[105] = {0, 0};
        require(lp.solve(left_bounds, 2).status == "infeasible");
        auto right_bounds = parent_bounds;
        right_bounds[105] = {1, 1};
        auto fixed = lp.solve(right_bounds, 2);
        require(fixed.status == "optimal" && std::abs(*fixed.objective - (sense == 1 ? 5 : 1)) < 1e-6);
        require(fixed.values.at(17) == 1 && fixed.values.at(105) == 1);
        require(parent_bounds == Bounds{{17, {1, 1}}});
        require(lp.solve(parent_bounds, 2).values == parent.values);
        require(std::abs(*lp.solve({}, 2).objective - *root.objective) < 1e-6);
        require(lp.solve({{17, {2, 3}}}, 2).status == "infeasible");
        auto stopped = lp.solve({}, 0);
        require(stopped.status == "limit" && !stopped.objective && stopped.values.empty());
        bool unknown_id = false;
        try { lp.solve({{999, {0, 1}}}, 2); } catch (const std::out_of_range&) { unknown_id = true; }
        require(unknown_id);
    }
    Instance unbounded{1, {{{17, "x", {}}, 3, 0, kHighsInf}}, {0, {{17, -1}}}, {}};
    auto result = LpRelaxation(unbounded).solve({}, 2);
    require(result.status == "unbounded" && !result.objective && result.values.empty());
    std::cout << "LP checks passed: relaxation, bounds reset, statuses, sense, offset and original IDs.\n";
}
