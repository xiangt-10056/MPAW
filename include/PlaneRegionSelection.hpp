#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <vector>

namespace native_region
{
using Key = std::array<long long, 7>;

inline Key key(const Eigen::Vector3d &world, const Eigen::Vector3d &normal, double offset)
{
    const double length = normal.norm();
    if (!world.allFinite() || !normal.allFinite() || !std::isfinite(offset) || length < 1e-9)
        throw std::runtime_error("invalid plane region geometry");
    Eigen::Vector3d canonical = normal / length;
    Eigen::Index largest;
    canonical.cwiseAbs().maxCoeff(&largest);
    const double sign = canonical[largest] < 0.0 ? -1.0 : 1.0;
    canonical *= sign;
    Key result;
    for (int axis = 0; axis < 3; ++axis)
    {
        result[axis] = static_cast<long long>(std::floor(canonical[axis] / .25 + .5));
        result[axis + 4] = static_cast<long long>(std::floor(world[axis] / 2.0));
    }
    result[3] = static_cast<long long>(std::floor(sign * offset / length / .2 + .5));
    return result;
}

inline std::vector<int> select(const std::vector<Eigen::Vector3d> &points,
                               const std::vector<Key> &keys, int budget)
{
    if (points.size() != keys.size()) throw std::runtime_error("plane region size mismatch");
    const int target = std::min(budget, static_cast<int>(points.size()));
    std::vector<int> order;
    if (target <= 0) return order;
    if (target == static_cast<int>(points.size()))
    {
        for (int index = 0; index < target; ++index) order.push_back(index);
        return order;
    }
    std::map<Key, int> identifiers;
    std::vector<int> labels;
    Eigen::Vector3d center = Eigen::Vector3d::Zero();
    for (int index = 0; index < static_cast<int>(points.size()); ++index)
    {
        if (!points[index].allFinite()) throw std::runtime_error("nonfinite region point");
        auto found = identifiers.find(keys[index]);
        if (found == identifiers.end())
            found = identifiers.emplace(keys[index], static_cast<int>(identifiers.size())).first;
        labels.push_back(found->second);
        center += points[index];
    }
    center /= points.size();
    std::vector<int> counts(identifiers.size(), 0);
    std::vector<unsigned char> used(points.size(), 0);
    std::vector<double> distances(points.size(), std::numeric_limits<double>::infinity());
    int cap = 1;
    while (static_cast<int>(order.size()) < target)
    {
        int current = -1;
        double farthest = -1.0;
        for (int index = 0; index < static_cast<int>(points.size()); ++index)
        {
            if (used[index] || counts[labels[index]] >= cap) continue;
            const double distance = order.empty() ? (points[index] - center).squaredNorm() : distances[index];
            if (distance > farthest)
            {
                current = index;
                farthest = distance;
            }
        }
        if (current < 0)
        {
            ++cap;
            continue;
        }
        order.push_back(current);
        used[current] = 1;
        ++counts[labels[current]];
        for (int index = 0; index < static_cast<int>(points.size()); ++index)
            distances[index] = std::min(distances[index], (points[index] - points[current]).squaredNorm());
    }
    return order;
}
}
