#pragma once

#include <cstddef>

#include <cognitive_wave/processing/window_type.hpp>
#include <cognitive_wave/signal/signal.hpp>

/**
 * @file processing/window.hpp
 * @brief Tapering a signal with a window function (symmetric form, both ends included).
 */

namespace cognitive::wave {
    /// The window itself, a tensor of `length` values (`length` at least 1).
    tensor<float> window_values(window_type type, std::size_t length);

    /// Multiplies every channel by the window of the signal's length.
    signal window(const signal& input, window_type type = window_type::hann);
    signal& window_inplace(signal& input, window_type type = window_type::hann);
}
