#include <random>

#include <cognitive_wave/generation/noise.hpp>

#include "detail/generate.hpp"

namespace cognitive::wave {
    signal white_noises(double duration, const noise_options& o) {
        constexpr std::string_view where = "white_noises()";
        const std::size_t frames = detail::frame_count(duration, o.sample_rate, where);
        detail::require_shape(frames, o.channels, where);
        if (!(std::isfinite(o.amplitude) && o.amplitude >= 0.0f)) {
            log::raise<log::code::signal_parameter>(where, "amplitude", o.amplitude);
        }

        std::mt19937_64 engine(o.seed ? *o.seed : std::random_device{}());
        std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
        std::vector<float> samples(frames * o.channels);
        for (float& x : samples) x = o.amplitude * uniform(engine);
        return signal::from_samples(samples, o.sample_rate, o.channels);
    }
}
