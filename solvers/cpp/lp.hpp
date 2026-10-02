#pragma once
// Provided LP relaxation interface. No branch-and-bound algorithm is implemented here.
#include "model.hpp"
#include "Highs.h"
#include <cmath>
#include <map>
#include <optional>
#include <stdexcept>

using Bounds = std::map<std::uint64_t, std::pair<double, double>>;
struct LpResult {
    std::string status;
    // Only an optimal LP supplies objective/values. An unfinished primal objective
    // must never be used as a valid node bound.
    std::optional<double> objective;
    std::map<std::uint64_t, double> values;
};

class LpRelaxation {
    Highs highs_;
    std::vector<std::uint64_t> ids_;
    std::map<std::uint64_t, HighsInt> columns_;
    std::vector<HighsInt> indices_;
    std::vector<double> lower_, upper_;

    static void checked(HighsStatus status) {
        if (status != HighsStatus::kOk) throw std::runtime_error("HiGHS API call failed");
    }
public:
    explicit LpRelaxation(const Instance& instance) {
        if (instance.variables.empty()) throw std::runtime_error("Expected a nonempty model");
        HighsLp lp;
        lp.num_col_ = static_cast<HighsInt>(instance.variables.size());
        lp.num_row_ = static_cast<HighsInt>(instance.constraints.size());
        for (const auto& v : instance.variables) {
            if (v.kind < 1 || v.kind > 3) throw std::runtime_error("Unsupported variable kind");
            const auto column = static_cast<HighsInt>(ids_.size());
            ids_.push_back(v.identity.id);
            columns_.emplace(v.identity.id, column);
            indices_.push_back(column);
            lower_.push_back(v.lower);
            upper_.push_back(v.upper);
        }
        lp.col_lower_ = lower_;
        lp.col_upper_ = upper_;
        lp.col_cost_.assign(ids_.size(), 0.0);
        for (const auto& [id, coefficient] : instance.objective.terms)
            lp.col_cost_[columns_.at(id)] += coefficient;
        lp.offset_ = instance.objective.constant;
        lp.sense_ = instance.sense == 1 ? ObjSense::kMinimize : ObjSense::kMaximize;
        lp.a_matrix_.format_ = MatrixFormat::kRowwise;
        lp.a_matrix_.start_.assign(1, 0);
        for (const auto& constraint : instance.constraints) {
            const double rhs = -constraint.function.constant;
            lp.row_lower_.push_back(constraint.equality == 1 ? rhs : -kHighsInf);
            lp.row_upper_.push_back(rhs);
            for (const auto& [id, coefficient] : constraint.function.terms) {
                lp.a_matrix_.index_.push_back(columns_.at(id));
                lp.a_matrix_.value_.push_back(coefficient);
            }
            lp.a_matrix_.start_.push_back(static_cast<HighsInt>(lp.a_matrix_.value_.size()));
        }
        checked(highs_.setOptionValue("output_flag", false));
        checked(highs_.setOptionValue("threads", 1));
        checked(highs_.setOptionValue("solver", "simplex"));
        checked(highs_.setOptionValue("allow_unbounded_or_infeasible", false));
        // No integrality vector: pass only the CONTINUOUS relaxation to HiGHS.
        checked(highs_.passModel(lp));
    }

    // Include ALL ancestor restrictions in bounds. Each call restores original
    // bounds first, so a sibling node never inherits the previous child's restrictions.
    LpResult solve(const Bounds& bounds, double seconds) {
        if (!std::isfinite(seconds) || seconds < 0) throw std::runtime_error("Invalid LP time budget");
        auto lower = lower_, upper = upper_;
        for (const auto& [id, limits] : bounds) {
            const auto column = columns_.at(id);
            if (std::isnan(limits.first) || std::isnan(limits.second)) throw std::runtime_error("NaN bound");
            lower[column] = std::max(lower[column], limits.first);
            upper[column] = std::min(upper[column], limits.second);
        }
        for (std::size_t col = 0; col < ids_.size(); ++col)
            if (lower[col] > upper[col]) return {"infeasible", std::nullopt, {}};
        if (seconds == 0) return {"limit", std::nullopt, {}};
        checked(highs_.changeColsBounds(static_cast<HighsInt>(ids_.size()), indices_.data(), lower.data(), upper.data()));
        // HiGHS clocks are cumulative. Give this LP call its own remaining budget.
        checked(highs_.setOptionValue("time_limit", highs_.getRunTime() + seconds));
        if (highs_.run() == HighsStatus::kError) throw std::runtime_error("HiGHS LP solve failed");
        switch (highs_.getModelStatus()) {
        case HighsModelStatus::kOptimal: {
            const auto& solution = highs_.getSolution();
            if (!solution.value_valid) throw std::runtime_error("Optimal LP has no primal solution");
            LpResult result{"optimal", highs_.getObjectiveValue(), {}};
            for (std::size_t col = 0; col < ids_.size(); ++col) result.values[ids_[col]] = solution.col_value[col];
            return result;
        }
        case HighsModelStatus::kInfeasible: return {"infeasible", std::nullopt, {}};
        case HighsModelStatus::kUnbounded: return {"unbounded", std::nullopt, {}};
        case HighsModelStatus::kUnboundedOrInfeasible: return {"unbounded_or_infeasible", std::nullopt, {}};
        case HighsModelStatus::kTimeLimit:
        case HighsModelStatus::kIterationLimit: return {"limit", std::nullopt, {}};
        default: throw std::runtime_error("LP ended without a usable certificate");
        }
    }
};
