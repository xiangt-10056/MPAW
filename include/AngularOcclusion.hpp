#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace mpaw
{
// Geometry-only soft evidence of returns behind a local depth discontinuity.
// Input points are in the LiDAR frame, after the usual range/stride filtering.
// The score is a heuristic, not a calibrated probability or a mirror label.
template <typename Cloud>
std::vector<float> angularOcclusion(const Cloud &points, double jump_scale)
{
    constexpr int width = 120, height = 60;  // 3 degrees in azimuth and elevation.
    constexpr double rad_to_bin = 60.0 / 3.14159265358979323846;
    const float inf = std::numeric_limits<float>::infinity();
    std::vector<float> nearest(width * height, inf), ranges(points.size());
    std::vector<int> cells(points.size(), -1);
    std::vector<float> result(points.size(), 0.0f);
    for (std::size_t i = 0; i < points.size(); ++i)
    {
        const auto &p = points[i];
        const double x = p.x, y = p.y, z = p.z;
        const double xy = std::sqrt(x*x + y*y);
        const double r = std::sqrt(xy*xy + z*z);
        if (!std::isfinite(r) || r <= 1e-6 || xy <= 1e-6) continue;
        const int u = (int(std::floor(std::atan2(y, x) * rad_to_bin)) + 3*width/2) % width;
        const int v = std::min(height-1, std::max(0, int(std::floor(std::atan2(z, xy)*rad_to_bin)) + height/2));
        cells[i] = v*width + u;
        ranges[i] = static_cast<float>(r);
        nearest[cells[i]] = std::min(nearest[cells[i]], ranges[i]);
    }
    for (std::size_t i = 0; i < points.size(); ++i)
    {
        if (cells[i] < 0) continue;
        const int u = cells[i] % width, v = cells[i] / width;
        const double r = ranges[i];
        const double tolerance = std::max(2.0*jump_scale, 0.05*r);
        double excess = 0.0;
        int support = 0;
        for (int y = std::max(v-2, 0); y <= std::min(v+2, height-1); ++y)
            for (int dx = -2; dx <= 2; ++dx)
            {
                const float d = nearest[y*width + (u+dx+width)%width];
                if (!std::isfinite(d)) continue;
                ++support;
                excess += std::min(1.0, std::max(0.0, (r-d-tolerance)/(2.0*tolerance)));
            }
        if (support >= 4) result[i] = static_cast<float>(excess/support);
    }
    return result;
}

inline float contextualScore(float raw, float occlusion)
{
    // Preserve strong depth evidence, suppress isolated intensity/edge triggers.
    return std::max(occlusion, raw * (0.5f + 0.5f * occlusion));
}
}
