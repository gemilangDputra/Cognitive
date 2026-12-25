#pragma once

#include <cognitive_wave/signal/signal.hpp>

/**
 * @file processing/amplitude.hpp
 * @brief Changing the range of the samples: normalize, rescale.
 *
 * All channels share one factor, so the balance between them is kept. Samples that are NaN or
 * infinite are an error (E1208).
 */

namespace cognitive::wave {
    /// Scales so that the largest absolute sample is `peak` (> 0). Silence stays silent (W1252).
    signal normalize(const signal& input, float peak = 1.0f);
    /// Maps [min, max] of the samples linearly onto [new_min, new_max]. A constant signal becomes
    /// the middle of the new range (W1252).
    signal rescale(const signal& input, float new_min, float new_max);

    signal& normalize_inplace(signal& input, float peak = 1.0f);
    signal& rescale_inplace(signal& input, float new_min, float new_max);
}
