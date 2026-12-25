#include <algorithm>
#include <cmath>
#include <utility>

#include "detail/checks.hpp"

namespace cognitive::wave {
    signal::signal(tensor<float> samples, std::size_t sample_rate)
        : samples_(std::move(samples)),
          frames_(samples_.shape()[0]),
          channels_(samples_.shape()[1]),
          sample_rate_(sample_rate) {}

    signal::signal(std::size_t frames, std::size_t channels, std::size_t sample_rate)
        : samples_((detail::require_shape(frames, channels, "signal()"),
                    tensor<float>::zeros({frames, channels}))),
          frames_(frames), channels_(channels), sample_rate_(sample_rate) {
        detail::require_sample_rate(sample_rate, "signal()");
    }

    signal signal::from_tensor(const tensor<float>& samples, std::size_t sample_rate) {
        detail::require_sample_rate(sample_rate, "from_tensor()");
        if (samples.ndim() != 1 && samples.ndim() != 2) {
            log::raise<log::code::signal_tensor_shape>("from_tensor()", shape_text(samples.shape()));
        }
        if (samples.size() == 0) {
            log::raise<log::code::signal_empty>("from_tensor()", samples.shape()[0],
                                                samples.ndim() == 2 ? samples.shape()[1] : std::size_t{1});
        }
        tensor<float> held = samples.requires_grad() ? samples.detach() : samples;
        if (held.ndim() == 1) held = held.unsqueeze(1);
        return signal(std::move(held), sample_rate);
    }

    signal signal::from_samples(std::span<const float> samples, std::size_t sample_rate, std::size_t channels) {
        detail::require_sample_rate(sample_rate, "from_samples()");
        detail::require_shape(samples.size(), channels, "from_samples()");
        if (samples.size() % channels != 0) {
            log::raise<log::code::signal_parameter>("from_samples()", "sample count (not a multiple of the channels)",
                                                    samples.size());
        }
        return signal(tensor<float>::from_flat({samples.size() / channels, channels}, samples), sample_rate);
    }

    tensor<float> signal::channel(std::size_t index) {
        if (index >= channels_) log::raise<log::code::signal_parameter>("channel()", "channel index", index);
        return samples_.select(1, static_cast<std::ptrdiff_t>(index));
    }

    tensor<float> signal::channel(std::size_t index) const {
        if (index >= channels_) log::raise<log::code::signal_parameter>("channel()", "channel index", index);
        return samples_.as_const().select(1, static_cast<std::ptrdiff_t>(index));
    }

    float signal::at(std::size_t frame, std::size_t channel) const { return samples_.at({frame, channel}); }

    std::vector<float> signal::to_vector() const {
        std::vector<float> out(size());
        const auto access = samples_.request_read();
        const float* data = access.data() + samples_.offset();
        const std::size_t frame_stride = samples_.stride()[0];
        const std::size_t channel_stride = samples_.stride()[1];
        for (std::size_t f = 0, i = 0; f < frames_; ++f) {
            for (std::size_t c = 0; c < channels_; ++c, ++i) {
                out[i] = data[f * frame_stride + c * channel_stride];
            }
        }
        return out;
    }

    float signal::peak() const {
        float result = 0.0f;
        for (float x : to_vector()) result = std::max(result, std::fabs(x));
        return result;
    }

    signal signal::clone() const { return detail::make_like(*this, to_vector(), channels_); }
}
