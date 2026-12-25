#pragma once

#include <cstddef>

#include <cognitive_wave/signal/signal.hpp>

/**
 * @file generation/discrete.hpp
 * @brief Impulse, step and ramp.
 *
 * `duration` is in seconds; positions are frame indices and must lie inside the signal (E1205).
 */

namespace cognitive::wave {
    struct discrete_options {
        std::size_t sample_rate = 44100;
        float amplitude = 1.0f;
        std::size_t channels = 1;
    };

    /// `amplitude` at `position`, zero elsewhere.
    signal impulse(double duration, std::size_t position = 0, const discrete_options& options = {});
    /// Zero before `start`, `amplitude` from `start` on.
    signal step_signal(double duration, std::size_t start = 0, const discrete_options& options = {});
    /// Zero up to `start`, then linear up to `amplitude` at the last frame.
    signal ramp_signal(double duration, std::size_t start = 0, const discrete_options& options = {});
}
