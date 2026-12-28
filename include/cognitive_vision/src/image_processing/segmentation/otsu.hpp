#pragma once

// Private: Otsu's choice from a histogram, shared by both devices.

#include <array>
#include <cstddef>

namespace cognitive::vision::detail {
    double otsu_from_histogram(const std::array<double, 256>& histogram, std::size_t samples);
}
