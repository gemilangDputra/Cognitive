#include <algorithm>

#include <cognitive_wave/processing/mix.hpp>

#include "detail/checks.hpp"

namespace cognitive::wave {
    signal mix(const signal& a, const signal& b, float gain_a, float gain_b) {
        if (a.sample_rate() != b.sample_rate()) {
            log::raise<log::code::signal_rate_mismatch>("mix()", a.sample_rate(), b.sample_rate());
        }
        const std::size_t ca = a.channels(), cb = b.channels();
        if (ca != cb && ca != 1 && cb != 1) log::raise<log::code::signal_channel_mismatch>("mix()", ca, cb);

        const std::size_t channels = std::max(ca, cb);
        std::vector<float> out(std::max(a.frames(), b.frames()) * channels, 0.0f);
        const auto add = [&](const signal& s, float gain) {
            const std::vector<float> x = s.to_vector();
            for (std::size_t f = 0; f < s.frames(); ++f) {
                for (std::size_t c = 0; c < channels; ++c) {
                    out[f * channels + c] += gain * x[f * s.channels() + (s.channels() == 1 ? 0 : c)];
                }
            }
        };
        add(a, gain_a);
        add(b, gain_b);
        return detail::make_like(a, out, channels);
    }
}
