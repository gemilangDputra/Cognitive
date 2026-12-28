#pragma once

// Private: the order-dependent steps of k-means, on the host for both devices.

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace cognitive::vision::detail {
    /// k-means++: the next centre, drawn with probability proportional to `distance` (n values).
    std::size_t draw_center(const float* distance, std::size_t n, std::mt19937& rng);
    /// Moves every centre to the mean of its pixels; an empty cluster keeps its centre.
    void update_centers(const float* pixels, const std::vector<std::int64_t>& labels, std::size_t k, std::size_t c,
                        std::vector<float>& centers);
}
