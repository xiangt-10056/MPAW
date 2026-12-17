#pragma once
#include <pcl/PCLPointCloud2.h>
#include <pcl/PCLPointField.h>
#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace mpaw
{
// PCL matches the exact field type. A UINT16 ring would otherwise be silently
// dropped by a point type with UINT8 ring. Check the whole organized cloud
// before mapping the low byte. The caller owns a copy of the ROS message.
inline void normalizeOusterRing(pcl::PCLPointCloud2 &cloud, int scan_lines)
{
    if (!cloud.width || !cloud.height) return;
    using Field = pcl::PCLPointField;
    auto ring = std::find_if(cloud.fields.begin(), cloud.fields.end(),
                             [](const Field &f) { return f.name == "ring"; });
    if (ring == cloud.fields.end() || ring->count != 1 ||
        (ring->datatype != Field::UINT8 && ring->datatype != Field::UINT16) ||
        scan_lines < 1 || scan_lines > 128 || cloud.is_bigendian)
        throw std::invalid_argument("Expected a little-endian Ouster cloud with a UINT8 or UINT16 ring");
    const bool wide = ring->datatype == Field::UINT16;
    if (std::size_t(ring->offset) + (wide ? 2 : 1) > cloud.point_step ||
        std::size_t(cloud.width) * cloud.point_step > cloud.row_step ||
        cloud.data.size() != std::size_t(cloud.height) * cloud.row_step)
        throw std::invalid_argument("Inconsistent Ouster point layout");
    for (std::size_t row = 0; row < cloud.height; ++row)
    {
        std::size_t offset = row * cloud.row_step + ring->offset;
        for (std::size_t col = 0; col < cloud.width; ++col, offset += cloud.point_step)
            if (cloud.data[offset] >= scan_lines || (wide && cloud.data[offset + 1]))
                throw std::invalid_argument("Ouster ring exceeds configured scan_line");
    }
    ring->datatype = Field::UINT8;
}
}
