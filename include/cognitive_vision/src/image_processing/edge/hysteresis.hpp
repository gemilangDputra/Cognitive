#pragma once

// Private: the second half of Canny, run on the host for both devices.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cognitive::vision::detail {
    /// `state`: 0 no edge, 1 weak candidate, 2 strong edge. Weak candidates connected (8 neighbours)
    /// to a strong edge become 2.
    void canny_hysteresis(std::vector<std::uint8_t>& state, std::size_t height, std::size_t width);
}
