#include "MpawEvidence.hpp"
#include "AngularOcclusion.hpp"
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
    const std::vector<float> other = {0.3f, 0.9f, 0.0f, 1.0f};
    auto means = mpaw::voxelMeanScores(*points, filtered, 0.5f, &other);
    for (std::size_t i = 0; i < means.size(); ++i)
        assert(std::abs(means[i] - (filtered[i].x < 0 ? 1.0 : 0.4)) < 1e-6);
    bool rejected = false;
    try { mpaw::voxelMeanScores(*points, filtered, 0.5f, &means); }
    catch (const std::invalid_argument &) { rejected = true; }
    assert(rejected);

    // A coherent arc straddling the azimuth seam plus a longer return.
    Cloud arc;
    for (double angle : {174.5, 177.5, 180.5, 183.5, 180.5})
    {
        const double r = arc.size() == 4 ? 6.0 : 3.0;
        Point q{};
        q.x = r * std::cos(angle * std::acos(-1.0) / 180.0);
        q.y = r * std::sin(angle * std::acos(-1.0) / 180.0);
        q.z = 0.0;
        arc.push_back(q);
    }
    const auto c = mpaw::angularOcclusion(arc, 0.06);
    assert(c.size() == 5 && c[4] == 1.0f);
    for (int i = 0; i < 4; ++i) assert(c[i] == 0.0f);
    std::reverse(arc.begin(), arc.end());
    const auto reversed = mpaw::angularOcclusion(arc, 0.06);
    assert(std::equal(c.begin(), c.end(), reversed.rbegin()));
    arc.resize(2);
    assert(mpaw::angularOcclusion(arc, 0.06).front() == 0.0f);
    assert(mpaw::contextualScore(0.8f, 0.f) == 0.4f);
}
