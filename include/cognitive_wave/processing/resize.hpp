#pragma once

#include <cstddef>

#include <cognitive_wave/signal/signal.hpp>

/**
 * @file processing/resize.hpp
 * @brief Changing the length: pad, crop. Both return a new signal with its own samples.
 *
 * For a view without copying, slice the tensor: `s.data().slice(0, begin, end)`.
 */

namespace cognitive::wave {
    /// Adds `before` and `after` frames of `value`.
    signal pad(const signal& input, std::size_t before, std::size_t after, float value = 0.0f);
    /// The frames [start, start + length); `length` must be at least 1 (E1205).
    signal crop(const signal& input, std::size_t start, std::size_t length);
}
