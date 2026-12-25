#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

#include <cognitive_wave/signal/signal.hpp>

/**
 * @file generation/noise.hpp
 * @brief White noise.
 */

namespace cognitive::wave {
    struct noise_options {
        std::size_t sample_rate = 44100;
        float amplitude = 1.0f;
        std::size_t channels = 1;
        /// The same seed gives the same samples (with the same standard library). Empty: random.
        std::optional<std::uint64_t> seed{};
    };

    /// Uniform white noise in [-amplitude, amplitude], independent per channel.
    signal white_noises(double duration, const noise_options& options = {});
}
