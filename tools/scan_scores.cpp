// Binary pipe used by evaluate_reflection_scores.py. No labels, normals or
// return numbers enter the FAST-LIO preprocessor.
#include "../src/preprocess.h"
#include "AngularOcclusion.hpp"
#include <cstdint>
#include <iostream>
#include <stdexcept>

namespace
{
struct Input { float x, y, z, intensity, ring; };
struct Result { std::uint32_t index; float score, intensity, jump, occlusion, context; };
static_assert(sizeof(Input) == 20 && sizeof(Result) == 24, "unexpected ABI");
}

int main(int argc, char **argv)
{
    if (argc != 4) return 2;
    const int lines = std::stoi(argv[1]), stride = std::stoi(argv[2]);
    const double blind = std::stod(argv[3]);
    if (lines <= 0 || lines > 128 || stride <= 0 || !std::isfinite(blind) || blind < 0)
        return 2;
    Preprocess p;
    p.set(false, OUST64, blind, stride);
    p.N_SCANS = lines;
    p.time_unit = NS;
    p.set_specular_parameters();
    PointCloudXYZI::Ptr out(new PointCloudXYZI);
    std::uint32_t size;
    while (std::cin.read(reinterpret_cast<char *>(&size), sizeof(size)))
    {
        if (size > 2000000 || !size) return 3;
        std::vector<Input> input(size);
        if (!std::cin.read(reinterpret_cast<char *>(input.data()), size * sizeof(Input))) return 4;
        pcl::PointCloud<ouster_ros::Point> src;
        src.reserve(size);
        for (const auto &row : input)
        {
            if (!std::isfinite(row.x) || !std::isfinite(row.y) || !std::isfinite(row.z) ||
                !std::isfinite(row.intensity) || !(row.ring >= 0 && row.ring < lines) ||
                row.ring != std::floor(row.ring)) return 5;
            ouster_ros::Point pt{};
            pt.x = row.x;
            pt.y = row.y;
            pt.z = row.z;
            pt.intensity = row.intensity;
            pt.ring = static_cast<std::uint8_t>(row.ring);
            src.push_back(pt);
        }
        sensor_msgs::PointCloud2::Ptr msg(new sensor_msgs::PointCloud2);
        pcl::toROSMsg(src, *msg);
        p.process(msg, out);
        const auto occlusion = mpaw::angularOcclusion(*out, 0.06);
        std::vector<Result> rows;
        for (std::size_t i = 0; i < out->size(); ++i)
        {
            const auto &pt = out->at(i);
            rows.push_back({static_cast<std::uint32_t>(p.pl_surf_source_indices.at(i)),
                            pt.normal_x, pt.normal_y, pt.normal_z, occlusion[i],
                            mpaw::contextualScore(pt.normal_x, occlusion[i])});
        }
        const std::uint32_t kept = rows.size();
        std::cout.write(reinterpret_cast<const char *>(&kept), sizeof(kept));
        std::cout.write(reinterpret_cast<const char *>(rows.data()), kept * sizeof(Result));
        std::cout.flush();
        if (!std::cout) return 6;
    }
    return std::cin.eof() && std::cin.gcount() == 0 ? 0 : 7;
}
