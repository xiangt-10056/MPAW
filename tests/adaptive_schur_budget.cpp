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
}
