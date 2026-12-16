#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace native_robust
{
inline std::vector<int> select(const std::vector<Eigen::Vector3d> &points,
                               const std::vector<Eigen::Vector3d> &normals,
                               const std::vector<double> &residuals,
                               const std::vector<double> &plane_quality,
                               int budget)
{
    const int count = static_cast<int>(points.size());
    const int target = std::min(count, std::max(0, budget));
    std::vector<int> selected;
    if (target == 0 || static_cast<int>(normals.size()) != count ||
        static_cast<int>(residuals.size()) != count || static_cast<int>(plane_quality.size()) != count)
        return selected;
    for (int index = 0; index < count; ++index)
        if (!points[index].allFinite() || !normals[index].allFinite() ||
            !std::isfinite(residuals[index]) || !std::isfinite(plane_quality[index]) ||
            normals[index].norm() < 1e-9)
            return selected;
    if (target == count)
    {
        for (int index = 0; index < count; ++index) selected.push_back(index);
        return selected;
    }

    std::vector<double> absolute_residuals(count);
    for (int index = 0; index < count; ++index) absolute_residuals[index] = std::abs(residuals[index]);
    std::vector<double> sorted = absolute_residuals;
    std::nth_element(sorted.begin(), sorted.begin() + count / 2, sorted.end());
    const double scale = std::max(1e-4, 1.4826 * sorted[count / 2]);

    std::array<int, 48> normal_counts{};
    std::vector<int> normal_bins(count);
    const double pi = std::acos(-1.0);
    for (int index = 0; index < count; ++index)
    {
        Eigen::Vector3d normal = normals[index].normalized();
        Eigen::Index largest;
        normal.cwiseAbs().maxCoeff(&largest);
        if (normal[largest] < 0.0) normal = -normal;
        const int azimuth = std::max(0, std::min(7, static_cast<int>(std::floor((std::atan2(normal.y(), normal.x()) + pi) / (pi / 4)))));
        const int elevation = std::max(0, std::min(5, static_cast<int>(std::floor((std::asin(std::max(-1.0, std::min(1.0, normal.z()))) + pi / 2) / (pi / 6)))));
        normal_bins[index] = azimuth * 6 + elevation;
    }

    Eigen::Vector3d center = Eigen::Vector3d::Zero();
    for (const auto &point : points) center += point;
    center /= static_cast<double>(count);
    std::vector<double> nearest(count, std::numeric_limits<double>::infinity());
    std::vector<unsigned char> used(count, 0);
    selected.reserve(target);
    for (int step = 0; step < target; ++step)
    {
        int best = -1;
        double maximum = -std::numeric_limits<double>::infinity();
        double maximum_distance = 0.0;
        for (int index = 0; index < count; ++index)
            if (!used[index]) maximum_distance = std::max(maximum_distance, step == 0 ? (points[index] - center).squaredNorm() : nearest[index]);
        for (int index = 0; index < count; ++index)
        {
            if (used[index]) continue;
            const double distance = step == 0 ? (points[index] - center).squaredNorm() : nearest[index];
            const double spatial = maximum_distance > 1e-12 ? distance / maximum_distance : 0.0;
            const double normal_novelty = 1.0 / std::sqrt(1.0 + normal_counts[normal_bins[index]]);
            const double robust_weight = 1.0 / (1.0 + std::pow(absolute_residuals[index] / scale, 2.0));
            const double fit_weight = std::max(0.0, std::min(1.0, plane_quality[index]));
            const double score = 0.65 * spatial + 0.15 * normal_novelty +
                                 0.10 * robust_weight + 0.10 * fit_weight;
            if (score > maximum)
            {
                maximum = score;
                best = index;
            }
        }
        if (best < 0) return std::vector<int>();
        selected.push_back(best);
        used[best] = 1;
        ++normal_counts[normal_bins[best]];
        for (int index = 0; index < count; ++index)
            nearest[index] = std::min(nearest[index], (points[index] - points[best]).squaredNorm());
    }
    return selected;
}
}
