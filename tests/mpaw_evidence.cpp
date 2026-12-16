#include "MpawEvidence.hpp"
#include <cassert>
#include <limits>

int main()
{
    using Point = pcl::PointXYZINormal;
    using Cloud = pcl::PointCloud<Point>;
    Cloud::Ptr points(new Cloud);
    for (int i = 0; i < 4; ++i)
    {
        Point p{};
        p.x = i == 3 ? -0.1f : 0.1f;
        p.y = 0.1f * i;
        p.z = 1.0f;
        p.normal_x = i == 0 ? 0.6f : 0.0f;
        p.normal_z = p.normal_x;
        p.curvature = i < 2 ? 3.0f : static_cast<float>(i - 2);
        points->push_back(p);
    }
    // Several observations from one scan cannot confirm a plane.
    auto same = mpaw::scanSupport(*points, {0, 1, 1}, 10);
    assert(same.scans == 1 && same.age == 3);
    auto multi = mpaw::scanSupport(*points, {0, 1, 2, 3}, 10);
    assert(multi.scans == 3 && multi.age == 0);
    assert(mpaw::scanSupport(*points, {0, 1}, 3).scans == 0);

    pcl::VoxelGrid<Point> filter;
    filter.setLeafSize(0.5f, 0.5f, 0.5f);
    filter.setInputCloud(points);
    Cloud filtered;
    filter.filter(filtered);
    assert(filtered.size() == 2);
    const auto before = filtered;
    mpaw::restoreScanScores(*points, filtered, 0.5f);
    for (std::size_t i = 0; i < filtered.size(); ++i)
    {
        const auto &p = filtered[i];
        assert((p.getVector3fMap() - before[i].getVector3fMap()).isZero());
        assert(p.curvature == before[i].curvature);
        assert(std::abs(p.normal_x - (p.x < 0 ? 0.0 : 0.2)) < 1e-6);
    }
    assert(mpaw::surfaceRisk(1.0, 1.0, 1.0) == 0.0);
    assert(mpaw::surfaceRisk(1.0, -1.0, 1.0) == 0.0);
    assert(mpaw::surfaceRisk(0.0, 0.0, 1.0) == 0.0);
    assert(mpaw::surfaceRisk(1.0, 0.0, 0.0) == 0.0);
    assert(mpaw::surfaceRisk(0.5, -0.5, 0.5) == 0.1875);
    assert(mpaw::surfaceRisk(1.0, 0.0, 1.0) == 1.0);
    assert(mpaw::surfaceRisk(std::numeric_limits<double>::quiet_NaN(), 0.0, 1.0) == 0.0);
}
