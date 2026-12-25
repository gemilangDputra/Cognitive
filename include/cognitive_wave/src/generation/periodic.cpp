#include <cmath>
#include <numbers>

#include <cognitive_wave/generation/periodic.hpp>

#include "detail/generate.hpp"

namespace cognitive::wave {
    namespace {
        /// `shape(p)` maps the position in the period, [0, 1), to [-1, 1].
        template<class Shape>
        signal periodic(double frequency, double duration, const periodic_options& o,
                        std::string_view where, Shape shape) {
            const std::size_t frames = detail::frame_count(duration, o.sample_rate, where);
            if (!(std::isfinite(frequency) && frequency >= 0.0)) {
                log::raise<log::code::signal_parameter>(where, "frequency", frequency);
            }
            if (!std::isfinite(o.phase)) log::raise<log::code::signal_parameter>(where, "phase", o.phase);
            const double rate = static_cast<double>(o.sample_rate);
            if (frequency >= rate / 2.0) log::warn<log::code::above_nyquist>(where, frequency, rate / 2.0);

            const double turn = o.phase / (2.0 * std::numbers::pi);
            return detail::fill_frames(frames, o.channels, o.sample_rate, o.amplitude, where, [&](std::size_t n) {
                double p = frequency * static_cast<double>(n) / rate + turn;
                p -= std::floor(p);
                return static_cast<float>(o.amplitude * shape(p));
            });
        }
    }

    signal sine_wave(double frequency, double duration, const periodic_options& options) {
        return periodic(frequency, duration, options, "sine_wave()",
                        [](double p) { return std::sin(2.0 * std::numbers::pi * p); });
    }

    signal cosine_wave(double frequency, double duration, const periodic_options& options) {
        return periodic(frequency, duration, options, "cosine_wave()",
                        [](double p) { return std::cos(2.0 * std::numbers::pi * p); });
    }

    signal square_wave(double frequency, double duration, const periodic_options& options) {
        return periodic(frequency, duration, options, "square_wave()",
                        [](double p) { return p < 0.5 ? 1.0 : -1.0; });
    }

    signal sawtooth_wave(double frequency, double duration, const periodic_options& options) {
        return periodic(frequency, duration, options, "sawtooth_wave()",
                        [](double p) { return 2.0 * p - 1.0; });
    }

    signal triangle_wave(double frequency, double duration, const periodic_options& options) {
        return periodic(frequency, duration, options, "triangle_wave()",
                        [](double p) { return 1.0 - 4.0 * std::fabs(p - 0.5); });
    }

    signal pulse_wave(double frequency, double duration, double duty, const periodic_options& options) {
        if (!(duty >= 0.0 && duty <= 1.0)) log::raise<log::code::signal_parameter>("pulse_wave()", "duty", duty);
        return periodic(frequency, duration, options, "pulse_wave()",
                        [duty](double p) { return p < duty ? 1.0 : 0.0; });
    }
}
