#pragma once

#include "ObservationTrust.hpp"
#include <pcl/point_cloud.h>
#include <pcl/kdtree/kdtree_flann.h>

namespace observation_trust
{
inline double median(std::vector<double> &values)
{
    const auto middle = values.begin() + values.size() / 2;
    std::nth_element(values.begin(), middle, values.end());
    return *middle;
}

template <typename Point>
std::vector<ScanEvidence> scanEvidence(const typename pcl::PointCloud<Point>::ConstPtr &cloud,
                                       const Config &config,
                                       const std::vector<unsigned char> *query_mask = nullptr)
{
    if (query_mask && query_mask->size() != cloud->size())
        throw std::invalid_argument("scan query/point identity mismatch");
    std::vector<ScanEvidence> result(cloud->size());
    if (query_mask && std::none_of(query_mask->begin(), query_mask->end(),
                                  [](unsigned char selected) { return selected != 0; })) return result;
    if (cloud->size() <= static_cast<std::size_t>(config.neighbors)) return result;
    typename pcl::PointCloud<Point>::Ptr finite(new pcl::PointCloud<Point>());
    finite->reserve(cloud->size());
    std::vector<double> finite_ranges;
    finite_ranges.reserve(cloud->size());
    for (const auto &point : cloud->points)
        if (std::isfinite(point.x) && std::isfinite(point.y) && std::isfinite(point.z) &&
            std::isfinite(point.intensity) && point.intensity >= 0.0)
        {
            finite->push_back(point);
            finite_ranges.push_back(std::sqrt(double(point.x) * point.x + double(point.y) * point.y +
                                              double(point.z) * point.z));
        }
    if (finite->size() <= static_cast<std::size_t>(config.neighbors)) return result;
    pcl::KdTreeFLANN<Point> tree;
    tree.setInputCloud(finite);
    std::vector<int> neighbors(config.neighbors + 1);
    std::vector<float> squared_distances(config.neighbors + 1);
    std::vector<double> intensities, ranges;
    intensities.reserve(config.neighbors);
    ranges.reserve(config.neighbors);
    for (std::size_t index = 0; index < cloud->size(); ++index)
    {
        if (query_mask && !(*query_mask)[index]) continue;
        const auto &point = cloud->points[index];
        if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z) ||
            !std::isfinite(point.intensity) || point.intensity < 0.0) continue;
        const double range = std::sqrt(double(point.x) * point.x + double(point.y) * point.y +
                                       double(point.z) * point.z);
        if (!(range > 0.0)) continue;
        result[index].evaluated = true;
        const int found = tree.nearestKSearch(point, config.neighbors + 1, neighbors, squared_distances);
        intensities.clear();
        ranges.clear();
        bool skipped_self = false;
        for (int neighbor = 0; neighbor < found; ++neighbor)
        {
            const auto &entry = finite->points[neighbors[neighbor]];
            if (!skipped_self && entry.x == point.x && entry.y == point.y && entry.z == point.z &&
                entry.intensity == point.intensity)
            {
                skipped_self = true;
                continue;
            }
            if (squared_distances[neighbor] > config.neighborhood_radius * config.neighborhood_radius)
                continue;
            intensities.push_back(entry.intensity);
            ranges.push_back(finite_ranges[neighbors[neighbor]]);
        }
        if (intensities.size() < static_cast<std::size_t>(config.neighbors)) continue;
        const double center_intensity = median(intensities);
        const double center_range = median(ranges);
        if (!(center_intensity > 1e-6) || !(center_range > 0.0)) continue;
        const double ratio = std::max(double(point.intensity), center_intensity) /
                             std::max(1e-6, std::min(double(point.intensity), center_intensity));
        result[index].valid = true;
        result[index].intensity = clipped((ratio - 1.0) / (config.intensity_ratio - 1.0));
        result[index].range = clipped(std::abs(range - center_range) /
                                      (center_range * config.range_contrast));
    }
    return result;
}
}
