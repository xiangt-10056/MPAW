#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

struct MeasurementSelectionPair
{
    std::vector<int> spatial;
    std::vector<int> balanced;
};

inline int measurement_direction_bin(const Eigen::Vector3d &source_normal)
{
    const double pi = std::acos(-1.0);
    Eigen::Vector3d normal = source_normal.normalized();
    Eigen::Index largest;
    normal.cwiseAbs().maxCoeff(&largest);
    if (normal[largest] < 0) normal = -normal;
    const int azimuth = static_cast<int>(
        std::floor((std::atan2(normal.y(), normal.x()) + pi) / (pi / 4)));
    const int elevation = static_cast<int>(
        std::floor((std::asin(std::max(-1.0, std::min(1.0, normal.z()))) + pi / 2) / (pi / 6)));
    return std::max(0, std::min(7, azimuth)) * 6 + std::max(0, std::min(5, elevation));
}

inline std::vector<int> select_measurements(const std::vector<Eigen::Vector3d> &points,
                                          const std::vector<Eigen::Vector3d> &normals,
                                          int budget, bool balanced)
{
    const int target = std::min(budget, static_cast<int>(points.size()));
    std::vector<int> order;
    order.reserve(points.size());
    if (target == static_cast<int>(points.size()))
    {
        for (int index = 0; index < target; ++index) order.push_back(index);
        return order;
    }
    if (target <= 0) return order;
    Eigen::Vector3d center = Eigen::Vector3d::Zero();
    for (const auto &point : points) center += point;
    center /= points.size();
    int first = 0;
    double farthest = -1.0;
    for (int index = 0; index < static_cast<int>(points.size()); ++index)
    {
        double distance = (points[index] - center).squaredNorm();
        if (distance > farthest) { farthest = distance; first = index; }
    }
    std::vector<double> distances(points.size(), std::numeric_limits<double>::infinity());
    int current = first;
    const int order_size = balanced ? points.size() : target;
    for (int step = 0; step < order_size; ++step)
    {
        order.push_back(current);
        for (int index = 0; index < static_cast<int>(points.size()); ++index)
            distances[index] = std::min(distances[index], (points[index] - points[current]).squaredNorm());
        distances[current] = -1.0;
        current = std::max_element(distances.begin(), distances.end()) - distances.begin();
    }
    if (!balanced) return order;
    const double pi = std::acos(-1.0);
    std::array<std::vector<int>, 48> bins;
    for (int index : order)
    {
        Eigen::Vector3d normal = normals[index].normalized();
        Eigen::Index largest;
        normal.cwiseAbs().maxCoeff(&largest);
        if (normal[largest] < 0) normal = -normal;
        int azimuth = std::floor((std::atan2(normal.y(), normal.x()) + pi) / (pi / 4));
        int elevation = std::floor((std::asin(std::max(-1.0, std::min(1.0, normal.z()))) + pi / 2) / (pi / 6));
        bins[std::max(0, std::min(7, azimuth)) * 6 + std::max(0, std::min(5, elevation))].push_back(index);
    }
    std::array<std::size_t, 48> offsets{};
    std::vector<int> selected;
    selected.reserve(target);
    while (static_cast<int>(selected.size()) < target)
        for (int bin = 0; bin < 48 && static_cast<int>(selected.size()) < target; ++bin)
            if (offsets[bin] < bins[bin].size()) selected.push_back(bins[bin][offsets[bin]++]);
    return selected;
}

inline MeasurementSelectionPair select_spatial_and_balanced_measurements(
    const std::vector<Eigen::Vector3d> &points,
    const std::vector<Eigen::Vector3d> &normals,
    int budget)
{
    MeasurementSelectionPair result;
    const int target = std::min(budget, static_cast<int>(points.size()));
    result.spatial.reserve(std::max(target, 0));
    result.balanced.reserve(std::max(target, 0));
    if (target <= 0) return result;
    if (target == static_cast<int>(points.size()))
    {
        for (int index = 0; index < target; ++index)
        {
            result.spatial.push_back(index);
            result.balanced.push_back(index);
        }
        return result;
    }

    std::array<int, 48> quotas{};
    std::vector<int> bin_for_point(points.size());
    for (int index = 0; index < static_cast<int>(points.size()); ++index)
    {
        const int bin = measurement_direction_bin(normals[index]);
        bin_for_point[index] = bin;
        ++quotas[bin];
    }

    int quota_count = 0;
    std::array<int, 48> assigned{};
    while (quota_count < target)
        for (int bin = 0; bin < 48 && quota_count < target; ++bin)
            if (assigned[bin] < quotas[bin])
            {
                ++assigned[bin];
                ++quota_count;
            }
    quotas = assigned;

    Eigen::Vector3d center = Eigen::Vector3d::Zero();
    for (const auto &point : points) center += point;
    center /= points.size();
    int first = 0;
    double farthest = -1.0;
    for (int index = 0; index < static_cast<int>(points.size()); ++index)
    {
        const double distance = (points[index] - center).squaredNorm();
        if (distance > farthest)
        {
            farthest = distance;
            first = index;
        }
    }

    std::array<std::vector<int>, 48> balanced_buckets;
    std::array<int, 48> collected{};
    std::vector<double> distances(points.size(), std::numeric_limits<double>::infinity());
    int current = first;
    int quotas_remaining = target;
    for (int step = 0; step < static_cast<int>(points.size()); ++step)
    {
        if (step < target) result.spatial.push_back(current);
        const int bin = bin_for_point[current];
        if (collected[bin] < quotas[bin])
        {
            balanced_buckets[bin].push_back(current);
            ++collected[bin];
            --quotas_remaining;
        }
        if (step + 1 >= target && quotas_remaining == 0) break;

        for (int index = 0; index < static_cast<int>(points.size()); ++index)
            distances[index] = std::min(distances[index], (points[index] - points[current]).squaredNorm());
        distances[current] = -1.0;
        current = std::max_element(distances.begin(), distances.end()) - distances.begin();
    }

    std::array<std::size_t, 48> offsets{};
    while (static_cast<int>(result.balanced.size()) < target)
        for (int bin = 0; bin < 48 && static_cast<int>(result.balanced.size()) < target; ++bin)
            if (offsets[bin] < balanced_buckets[bin].size())
                result.balanced.push_back(balanced_buckets[bin][offsets[bin]++]);
    return result;
}
