#include <cognitive_wave/generation/discrete.hpp>

#include "detail/generate.hpp"

namespace cognitive::wave {
    namespace {
        std::size_t frames_with_position(double duration, std::size_t position, const discrete_options& o,
                                         std::string_view where) {
            const std::size_t frames = detail::frame_count(duration, o.sample_rate, where);
            if (position >= frames) {
                log::raise<log::code::signal_region>(where, position, std::size_t{1}, frames);
            }
            return frames;
        }
    }

    signal impulse(double duration, std::size_t position, const discrete_options& o) {
        const std::size_t frames = frames_with_position(duration, position, o, "impulse()");
        return detail::fill_frames(frames, o.channels, o.sample_rate, o.amplitude, "impulse()",
                                   [&](std::size_t n) { return n == position ? o.amplitude : 0.0f; });
    }

    signal step_signal(double duration, std::size_t start, const discrete_options& o) {
        const std::size_t frames = frames_with_position(duration, start, o, "step_signal()");
        return detail::fill_frames(frames, o.channels, o.sample_rate, o.amplitude, "step_signal()",
                                   [&](std::size_t n) { return n >= start ? o.amplitude : 0.0f; });
    }

    signal ramp_signal(double duration, std::size_t start, const discrete_options& o) {
        const std::size_t frames = frames_with_position(duration, start, o, "ramp_signal()");
        const std::size_t span = frames - 1 - start;
        return detail::fill_frames(frames, o.channels, o.sample_rate, o.amplitude, "ramp_signal()",
                                   [&](std::size_t n) {
            if (n < start) return 0.0f;
            if (span == 0) return o.amplitude;   // the ramp starts on the last frame
            return static_cast<float>(o.amplitude * (static_cast<double>(n - start) / static_cast<double>(span)));
        });
    }
}
