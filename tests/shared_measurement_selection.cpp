#include "measurement_selection.h"

#include <cassert>
#include <random>

static std::vector<Eigen::Vector3d> makePoints(int count, unsigned int seed)
{
    std::mt19937 generator(seed);
    std::uniform_real_distribution<double> distribution(-20.0, 20.0);
    std::vector<Eigen::Vector3d> points;
    points.reserve(count);
    for (int index = 0; index < count; ++index)
        points.emplace_back(distribution(generator), distribution(generator), distribution(generator));
    return points;
}

static std::vector<Eigen::Vector3d> makeNormals(int count, unsigned int seed)
{
    std::mt19937 generator(seed);
    std::normal_distribution<double> distribution;
    std::vector<Eigen::Vector3d> normals;
    normals.reserve(count);
    for (int index = 0; index < count; ++index)
    {
        if (index % 7 == 0)
        {
            Eigen::Vector3d normal = Eigen::Vector3d::UnitX();
            if (index % 2 == 0) normal = -normal;
            normals.push_back(normal);
        }
        else
            normals.emplace_back(distribution(generator), distribution(generator), distribution(generator));
    }
    return normals;
}

static void checkEquivalent(int count, int budget, unsigned int seed)
{
    const auto points = makePoints(count, seed);
    const auto normals = makeNormals(count, seed + 1);
    const auto expected_spatial = select_measurements(points, normals, budget, false);
    const auto expected_balanced = select_measurements(points, normals, budget, true);
    const auto actual = select_spatial_and_balanced_measurements(points, normals, budget);
    assert(actual.spatial == expected_spatial);
    assert(actual.balanced == expected_balanced);
}

int main()
{
    checkEquivalent(0, 400, 1);
    checkEquivalent(25, 400, 2);
    checkEquivalent(401, 400, 3);
    checkEquivalent(800, 400, 4);
    checkEquivalent(2500, 400, 5);
    checkEquivalent(1200, 37, 6);
    checkEquivalent(600, 600, 7);
}
