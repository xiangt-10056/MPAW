#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
#include <Eigen/Core>

namespace native_quality
{
inline std::vector<int> select(const std::vector<Eigen::Vector3d> &points,
                               const std::vector<double> &residuals,
                               int budget)
{
    const int count = static_cast<int>(points.size());
    const int target = std::min(count, std::max(0, budget));
    std::vector<int> selected;
    if (target == 0 || static_cast<int>(residuals.size()) != count) return selected;
    if (target == count)
    {
        for (int index = 0; index < count; ++index) selected.push_back(index);
        return selected;
    }
    std::vector<double> finite;
    for (double value : residuals) if (std::isfinite(value)) finite.push_back(std::abs(value));
    if (finite.empty()) return selected;
    std::nth_element(finite.begin(), finite.begin() + finite.size() / 2, finite.end());
    const double median = std::max(1e-6, finite[finite.size() / 2]);
    const double gate = std::max(0.08, 3.0 * median);
    std::vector<int> trusted;
    for (int index = 0; index < count; ++index)
        if (std::isfinite(residuals[index]) && std::abs(residuals[index]) <= gate) trusted.push_back(index);
    if (static_cast<int>(trusted.size()) < target)
    {
        trusted.clear();
        for (int index = 0; index < count; ++index) trusted.push_back(index);
    }
    Eigen::Vector3d center = Eigen::Vector3d::Zero();
    for (int index : trusted) center += points[index];
    center /= static_cast<double>(trusted.size());
    int first = trusted.front();
    double farthest = -1.0;
    for (int index : trusted)
    {
        const double distance = (points[index] - center).squaredNorm();
        if (distance > farthest) { farthest = distance; first = index; }
    }
    std::vector<double> nearest(count, std::numeric_limits<double>::infinity());
    std::vector<unsigned char> used(count, 0);
    for (int step = 0; step < target; ++step)
    {
        int best = -1;
        double best_distance = -1.0;
        for (int index : trusted)
        {
            if (used[index]) continue;
            const double distance = step == 0 ?
                (points[index] - center).squaredNorm() : nearest[index];
            if (distance > best_distance) { best_distance = distance; best = index; }
        }
        if (best < 0) return std::vector<int>();
        selected.push_back(best);
        used[best] = 1;
        for (int index : trusted)
            nearest[index] = std::min(nearest[index], (points[index] - points[best]).squaredNorm());
    }
    return selected;
}
}
