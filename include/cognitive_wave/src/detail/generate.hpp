#pragma once

// Shared argument handling of the generators (private).

#include <cmath>
#include <cstddef>
#include <string_view>
#include <vector>

#include "detail/checks.hpp"

namespace cognitive::wave::detail {
    /// `duration` seconds as a whole number of frames (at least 1).
    inline std::size_t frame_count(double duration, std::size_t rate, std::string_view where) {
        require_sample_rate(rate, where);
        const double frames = std::round(duration * static_cast<double>(rate));
        // 2^40 frames is far beyond memory, and keeps the conversion to an integer defined.
        if (!(frames >= 1.0 && frames <= 1099511627776.0)) {
            log::raise<log::code::signal_parameter>(where, "duration", duration);
        }
        return static_cast<std::size_t>(frames);
    }

    /// A signal whose frame `n` is `value(n)` on every channel.
    template<class Value>
    signal fill_frames(std::size_t frames, std::size_t channels, std::size_t rate, float amplitude,
                       std::string_view where, Value value) {
        require_shape(frames, channels, where);
        if (!std::isfinite(amplitude)) log::raise<log::code::signal_parameter>(where, "amplitude", amplitude);
        std::vector<float> samples(frames * channels);
        for (std::size_t n = 0, i = 0; n < frames; ++n) {
            const float x = value(n);
            for (std::size_t c = 0; c < channels; ++c, ++i) samples[i] = x;
        }
        return signal::from_samples(samples, rate, channels);
    }
}
