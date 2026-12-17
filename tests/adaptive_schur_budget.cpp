#include "AdaptiveSchurBudget.hpp"

#include <cassert>
#include <string>

int main()
{
    using native_direction::adaptiveBudget;
    Eigen::MatrixXd jacobian = Eigen::MatrixXd::Zero(9, 6);
    jacobian.topRows(6).diagonal() << 2.0, 3.0, 4.0, 1.0, 1.0, 1.0;
    jacobian.block<3, 3>(6, 0).diagonal() << 1.0, 2.0, 3.0;
    const auto full = native_direction::characterize(jacobian);
    const auto selected = native_direction::characterize(jacobian.topRows(6));
    assert(full.valid && full.translation_rank == 3);
    const auto low = adaptiveBudget(full, selected, 900, 400, 0.9);
    assert(low.use_full && std::abs(low.retention - 0.8) < 1e-12);
    assert(!adaptiveBudget(full, selected, 900, 400, 0.79).use_full);
    assert(!adaptiveBudget(full, selected, 400, 400, 0.9).use_full);
    const auto large_low = adaptiveBudget(full, selected, 1601, 400, 0.9);
    assert(large_low.use_full && std::string(large_low.reason) == "low_retention");
    assert(!adaptiveBudget(full, full, 1800, 400, 0.9).use_full);
    auto no_y = jacobian;
    no_y.col(1).setZero();
    const auto lost_axis = adaptiveBudget(full, native_direction::characterize(no_y), 900, 400, 0.9);
    assert(lost_axis.use_full && std::abs(lost_axis.retention - 1.0) < 1e-12);
    assert(std::string(lost_axis.reason) == "selected_rank_unavailable");
    auto nonfinite = full;
    nonfinite.translation(0) = std::numeric_limits<double>::infinity();
    assert(adaptiveBudget(nonfinite, full, 2000, 400, 0.9).use_full);

    jacobian.col(0).setZero();
    const auto rank_deficient = native_direction::characterize(jacobian);
    const auto unobservable = adaptiveBudget(rank_deficient, selected, 900, 400, 0.9);
    assert(unobservable.use_full && std::isnan(unobservable.retention));
    const auto large_unobservable = adaptiveBudget(rank_deficient, selected, 1800, 400, 0.9);
    assert(large_unobservable.use_full && std::isnan(large_unobservable.retention));
    const auto missing_selected = adaptiveBudget(full, {}, 900, 400, 0.9);
    assert(missing_selected.use_full && missing_selected.retention == 0.0);

    const native_direction::DenseGuard dense{true};
    auto dense_full = full;
    dense_full.translation << 160.0, 570.0, 800.0;
    dense_full.translation_schur = dense_full.translation.asDiagonal();
    auto dense_part = full;
    dense_part.translation << 20.0, 90.0, 160.0;
    dense_part.translation_schur = dense_part.translation.asDiagonal();
    const auto allowed = adaptiveBudget(dense_full, dense_part, 2000, 400, 0.9, dense);
    assert(!allowed.use_full && std::string(allowed.reason) == "dense_supported");
    assert(allowed.retention == 0.125);
    assert(adaptiveBudget(dense_full, dense_part, 2000, 400, 0.9).use_full);
    assert(adaptiveBudget(dense_full, dense_part, 1600, 400, 0.9, dense).use_full);
    assert(adaptiveBudget(dense_full, dense_part, 2001, 400, 0.9, dense).use_full);
    auto weak_subset = dense_part;
    weak_subset.translation(0) = 19.9;
    weak_subset.translation_schur(1, 1) = 19.9; // weak axis changed
    assert(adaptiveBudget(dense_full, weak_subset, 2000, 400, 0.9, dense).use_full);
    dense_part.translation_rank = 2;
    assert(adaptiveBudget(dense_full, dense_part, 2000, 400, 0.9, dense).use_full);
    dense_part.translation_rank = 3;
    dense_part.translation_schur(0, 0) = std::numeric_limits<double>::quiet_NaN();
    assert(adaptiveBudget(dense_full, dense_part, 2000, 400, 0.9, dense).use_full);
    assert(adaptiveBudget(rank_deficient, selected, 2000, 400, 0.9, dense).use_full);
    auto bad_guard = dense;
    bad_guard.min_density = std::numeric_limits<double>::infinity();
    assert(!bad_guard.valid());
    bad_guard.min_density = 4.0;
    bad_guard.min_full_per_row = -1.0;
    assert(!bad_guard.valid());
}
