#pragma once

#include "NativeDirectionSelection.hpp"

namespace native_direction
{
struct BudgetDecision
{
    bool use_full = false;
    double retention = std::numeric_limits<double>::quiet_NaN();
    const char *reason = "full_rank_unavailable";
};

inline BudgetDecision adaptiveBudget(const Information &full, const Information &selected,
                                     int candidates, int budget, double minimum_retention)
{
    BudgetDecision decision;
    if (candidates <= budget)
    {
        decision.reason = "within_fixed_budget";
        return decision;
    }
    if (!full.valid || full.translation_rank != 3 || !std::isfinite(full.translation(0)) ||
        full.translation(0) <= 1e-9)
    {
        decision.use_full = true;
        decision.reason = "full_rank_unavailable";
        return decision;
    }

    // Compare the two information matrices along the same full-set weak axis.
    const auto &weak = full.weak_direction;
    const double projected = weak.dot(selected.translation_schur * weak);
    decision.retention = selected.valid && std::isfinite(projected) ?
        std::max(0.0, projected) / full.translation(0) : 0.0;
    // A subset can preserve the weakest axis while losing a different axis.
    if (!selected.valid || selected.translation_rank != 3)
    {
        decision.use_full = true;
        decision.reason = "selected_rank_unavailable";
        return decision;
    }
    decision.use_full = !std::isfinite(decision.retention) ||
                        decision.retention < minimum_retention;
    decision.reason = decision.use_full ? "low_retention" : "retained";
    return decision;
}
}
