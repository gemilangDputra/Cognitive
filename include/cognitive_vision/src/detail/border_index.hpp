#pragma once

// Private helper of the cognitive_vision sources (not installed, not part of the public API).

#include <cstddef>

#include <cognitive_vision/image/border.hpp>

namespace cognitive::vision::detail {
    /// Index of the pixel to read for position `i` of an axis of length `n` (any `i`), or -1 when the
    /// border mode is `constant` and `i` lies outside.
    inline std::ptrdiff_t border_index(std::ptrdiff_t i, std::ptrdiff_t n, border_mode mode) noexcept {
        if (i >= 0 && i < n) return i;
        switch (mode) {
            case border_mode::constant:  return -1;
            case border_mode::replicate: return i < 0 ? 0 : n - 1;
            case border_mode::reflect: {
                if (n == 1) return 0;
                const std::ptrdiff_t period = 2 * (n - 1);
                std::ptrdiff_t m = i % period;
                if (m < 0) m += period;
                return m < n ? m : period - m;
            }
        }
        return -1;
    }
}
