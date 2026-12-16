#pragma once

#include <algorithm>
#include <numeric>
#include <random>
#include <vector>

namespace native_random
{
inline std::vector<int> select(int candidates, int budget, unsigned int frame)
{
    std::vector<int> indices(std::max(0, candidates));
    std::iota(indices.begin(), indices.end(), 0);
    std::mt19937 generator(0x6b1d5eedu ^ frame);
    std::shuffle(indices.begin(), indices.end(), generator);
    indices.resize(std::min(static_cast<int>(indices.size()), std::max(0, budget)));
    return indices;
}
}
