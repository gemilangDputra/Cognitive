#pragma once

#include <cstddef>
#include <limits>

namespace cognitive {
    /// Marks "up to the end of the dimension" in `slice::stop`.
    inline constexpr std::ptrdiff_t slice_end = std::numeric_limits<std::ptrdiff_t>::max();

    /**
     * @brief One-dimensional slice `start:stop:step`, numpy rules.
     *
     * Negative `start` / `stop` count from the end; out-of-range values are
     * clamped (so a slice never throws for being too long). `step` must be
     * >= 1: strides are unsigned, so reversed views are not supported.
     *
     * @code
     *   t(slice{1, 3}, slice{})        // rows 1..2, all columns
     *   t[slice{.step = 2}]            // every second row
     *   t(slice{-2}, 0)                // last two rows of column 0
     * @endcode
     */
    struct slice {
        std::ptrdiff_t start = 0;
        std::ptrdiff_t stop = slice_end;
        std::ptrdiff_t step = 1;
    };
}
