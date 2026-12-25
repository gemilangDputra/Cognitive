#pragma once

// Private argument checks and helpers of the cognitive_wave sources (not part of the public API).

#include <cmath>
#include <cstddef>
#include <span>
#include <string_view>
#include <vector>

#include <cognitive/log/report.hpp>
#include <cognitive_wave/signal/signal.hpp>

namespace cognitive::wave::detail {
    inline void require_sample_rate(std::size_t rate, std::string_view where) {
        if (rate == 0) log::raise<log::code::signal_sample_rate>(where);
    }

    inline void require_shape(std::size_t frames, std::size_t channels, std::string_view where) {
        if (frames == 0 || channels == 0) log::raise<log::code::signal_empty>(where, frames, channels);
    }

    inline void require_finite(std::span<const float> samples, std::string_view where) {
        for (std::size_t i = 0; i < samples.size(); ++i) {
            if (!std::isfinite(samples[i])) log::raise<log::code::signal_non_finite>(where, i);
        }
    }

    /// A new signal with the sample rate and metadata of `source`.
    inline signal make_like(const signal& source, const std::vector<float>& samples, std::size_t channels) {
        signal out = signal::from_samples(samples, source.sample_rate(), channels);
        out.metadata() = source.metadata();
        return out;
    }

    /// Writes `result` (same size) into the samples of `target`. The result is computed before the
    /// write lock is taken, so no two locks are ever held together.
    inline signal& store(signal& target, const signal& result) {
        const std::vector<float> values = result.to_vector();
        tensor<float> pixels = target.data();
        const std::size_t offset = pixels.offset();
        const std::size_t frame_stride = pixels.stride()[0];
        const std::size_t channel_stride = pixels.stride()[1];
        auto access = pixels.request_write();
        float* data = access.data() + offset;
        for (std::size_t f = 0, i = 0; f < target.frames(); ++f) {
            for (std::size_t c = 0; c < target.channels(); ++c, ++i) {
                data[f * frame_stride + c * channel_stride] = values[i];
            }
        }
        return target;
    }
}
