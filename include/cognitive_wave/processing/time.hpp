#pragma once

#include <cstddef>

#include <cognitive_wave/signal/signal.hpp>

/**
 * @file processing/time.hpp
 * @brief Moving samples along time: shift, reverse. The length does not change.
 */

namespace cognitive::wave {
    /// `offset > 0` delays, `offset < 0` advances; the uncovered frames become `fill`.
    signal shift(const signal& input, std::ptrdiff_t offset, float fill = 0.0f);
    /// Plays backwards; the channels keep their places.
    signal reverse(const signal& input);

    signal& shift_inplace(signal& input, std::ptrdiff_t offset, float fill = 0.0f);
    signal& reverse_inplace(signal& input);
}
