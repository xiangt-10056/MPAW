#pragma once

#include <pcl/filters/voxel_grid.h>
#include <algorithm>
#include <vector>
#include <cmath>
#include <stdexcept>

namespace mpaw
{
struct Support
{
    int scans = 0;
    int age = 0;
};

// Each candidate carries its age in the history copy, never in the input scan.
template <typename Cloud>
Support scanSupport(const Cloud &cluster, const std::vector<int> &inliers, int window)
{
    Support support{0, window};
    std::vector<unsigned char> seen(window, 0);
    for (int index : inliers)
    {
        const int age = static_cast<int>(cluster[index].curvature);
        if (age < 0 || age >= window || seen[age]) continue;
        seen[age] = 1;
        ++support.scans;
        support.age = std::min(support.age, age);
    }
    return support;
}

inline double surfaceRisk(double scan_score, double weak_projection, double freshness)
{
    if (!std::isfinite(scan_score) || !std::isfinite(weak_projection) ||
        !std::isfinite(freshness)) return 0.0;
    const double guard = std::max(0.0, 1.0 - weak_projection * weak_projection);
    return guard * std::min(1.0, std::max(0.0, scan_score)) *
           std::min(1.0, std::max(0.0, freshness));
}

// PCL normalizes the normal fields of PointXYZINormal during voxel filtering.
// A scalar intensity channel preserves the arithmetic mean of the scan score.
template <typename Point>
std::vector<float> voxelMeanScores(const pcl::PointCloud<Point> &source,
                                   const pcl::PointCloud<Point> &centroids,
                                   float leaf_size, const std::vector<float> *values = nullptr)
{
    if (values && values->size() != source.size())
        throw std::invalid_argument("MPAW source score count mismatch");
    pcl::PointCloud<pcl::PointXYZI>::Ptr scores(new pcl::PointCloud<pcl::PointXYZI>());
    scores->reserve(source.size());
    for (std::size_t index = 0; index < source.size(); ++index)
    {
        const auto &point = source[index];
        if (!pcl::isFinite(point)) continue;
        pcl::PointXYZI sample;
        sample.x = point.x;
        sample.y = point.y;
        sample.z = point.z;
        const float value = values ? (*values)[index] : point.normal_x;
        sample.intensity = std::isfinite(value) ? value : 0.0f;
        scores->push_back(sample);
    }
    pcl::VoxelGrid<pcl::PointXYZI> filter;
    filter.setLeafSize(leaf_size, leaf_size, leaf_size);
    filter.setInputCloud(scores);
    pcl::PointCloud<pcl::PointXYZI> means;
    filter.filter(means);
    if (means.size() != centroids.size())
        throw std::runtime_error("MPAW voxel count mismatch");
    std::vector<float> result;
    result.reserve(means.size());
    for (std::size_t i = 0; i < means.size(); ++i)
    {
        if ((centroids[i].getVector3fMap() - means[i].getVector3fMap()).squaredNorm() > 1e-8f)
            throw std::runtime_error("MPAW voxel position mismatch");
        result.push_back(means[i].intensity);
    }
    return result;
}

template <typename Point>
void restoreScanScores(const pcl::PointCloud<Point> &source, pcl::PointCloud<Point> &centroids,
                       float leaf_size)
{
    const auto scores = voxelMeanScores(source, centroids, leaf_size);
    for (std::size_t i = 0; i < scores.size(); ++i)
        centroids[i].normal_x = scores[i];
}
}
