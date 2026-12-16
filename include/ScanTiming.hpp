#pragma once

#include <cmath>

namespace scan_timing
{
enum class Status { valid, empty, invalid };

struct Endpoint
{
    Status status;
    double relative_seconds;
};

template <typename Points>
Endpoint maximum_time(const Points &points)
{
    if (points.empty()) return {Status::empty, 0.0};
    double maximum_ms = 0.0;
    for (const auto &point : points)
    {
        const double milliseconds = static_cast<double>(point.curvature);
        if (!std::isfinite(milliseconds) || milliseconds < 0.0)
            return {Status::invalid, 0.0};
        if (milliseconds > maximum_ms) maximum_ms = milliseconds;
    }
    return {Status::valid, maximum_ms / 1000.0};
}

inline bool imu_covers_end(double latest_imu, double scan_end)
{
    return std::isfinite(latest_imu) && std::isfinite(scan_end) && latest_imu >= scan_end;
}
}
