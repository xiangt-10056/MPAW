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

// The dense gate uses the minimum eigenvalue across *all* translation axes.
// The constants are in units of unit-normal point-to-plane rows, before the
// filter's global noise multiplier. They do not apply to arbitrary whitenings.
struct DenseGuard
{
    bool enabled = false;
    double min_full_per_row = 0.08;
    double min_subset_per_row = 0.05;
    double min_density = 4.0;

    bool valid() const
    {
        return std::isfinite(min_density) && min_density >= 1.0 &&
            min_full_per_row > 0.0 && min_full_per_row <= 1.0 / 3 &&
            min_subset_per_row > 0.0 && min_subset_per_row <= 1.0 / 3;
    }
};

inline BudgetDecision adaptiveBudget(const Information &full, const Information &selected,
                                     int candidates, int budget, double minimum_retention,
                                     const DenseGuard &dense = {})
{
    BudgetDecision decision;
    if (candidates <= budget)
    {
        decision.reason = "within_fixed_budget";
        return decision;
    }
    if (!full.valid || full.translation_rank != 3 || !full.translation.allFinite() ||
        !full.weak_direction.allFinite() || full.translation(0) <= 1e-9)
    {
        decision.use_full = true;
        return decision;
    }

    // Compare the two information matrices along the same full-set weak axis.
    const auto &weak = full.weak_direction;
    const double projected = weak.dot(selected.translation_schur * weak);
    decision.retention = selected.valid && std::isfinite(projected) ?
        std::max(0.0, projected) / full.translation(0) : 0.0;
    // A subset can preserve the weakest axis while losing a different axis.
    if (!selected.valid || selected.translation_rank != 3 || !selected.translation.allFinite() ||
        selected.translation(0) <= 1e-9 || !std::isfinite(projected) || projected <= 0.0)
    {
        decision.use_full = true;
        decision.reason = "selected_rank_unavailable";
        return decision;
    }
    if (std::isfinite(decision.retention) && decision.retention >= minimum_retention)
    {
        decision.reason = "retained";
        return decision;
    }
    // A dense scan may have redundant rows. Relax only the relative threshold,
    // and only if the two independent absolute information floors are met.
    if (dense.enabled && dense.valid() && budget > 0 &&
        candidates > dense.min_density * budget &&
        full.translation(0) >= dense.min_full_per_row * candidates &&
        selected.translation(0) >= dense.min_subset_per_row * budget &&
        std::isfinite(decision.retention))
    {
        decision.reason = "dense_supported";
        return decision;
    }
    decision.use_full = true;
    decision.reason = "low_retention";
    return decision;
}
}
