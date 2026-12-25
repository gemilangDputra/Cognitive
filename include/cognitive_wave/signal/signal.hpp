#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include <cognitive/tensor/core.hpp>
#include <cognitive_wave/module.hpp>
#include <cognitive_wave/processing/window_type.hpp>
#include <cognitive_wave/signal/metadata.hpp>

/**
 * @file signal/signal.hpp
 * @brief `wave::signal`: sampled audio stored as a `tensor<float>` of shape (frames, channels).
 *
 *  - Layout: (frames, channels); a mono signal is (frames, 1). Row by row this is the interleaved
 *    order of audio files.
 *  - Values: `float`, nominally in [-1, 1]. Operations may leave that range (`mix`); only encoding
 *    to an integer or lossy format clips.
 *  - A signal is never empty: frames, channels and the sample rate are at least 1.
 *
 * Like `tensor`, a `signal` is a handle: copying it shares the samples, `clone()` is the deep copy.
 * Signal operations do not record autograd gradients.
 *
 * Every operation is a free function (in processing/) and a member; where the result keeps the
 * size there is also a `name_inplace` form that writes into the samples of this signal.
 *
 * Note: `<csignal>` declares a function `::signal`, so write `wave::signal` rather than
 * `using namespace cognitive::wave;`.
 */

namespace cognitive::wave {
    class signal {
    public:
        using value_type = float;

        /// Silence (all zeros).
        explicit signal(std::size_t frames, std::size_t channels = 1, std::size_t sample_rate = 44100);

        /// Wraps a tensor of shape (frames) or (frames, channels). The samples are shared, not
        /// copied, and are detached from any autograd graph.
        static signal from_tensor(const tensor<float>& samples, std::size_t sample_rate);

        /// Copies interleaved samples (frame by frame). `samples.size()` must be a multiple of `channels`.
        static signal from_samples(std::span<const float> samples, std::size_t sample_rate,
                                   std::size_t channels = 1);

        std::size_t sample_rate() const noexcept { return sample_rate_; }
        std::size_t frames() const noexcept { return frames_; }
        std::size_t channels() const noexcept { return channels_; }
        /// Number of samples: frames * channels.
        std::size_t size() const noexcept { return frames_ * channels_; }
        /// Length in seconds.
        double duration() const noexcept {
            return static_cast<double>(frames_) / static_cast<double>(sample_rate_);
        }

        signal_metadata& metadata() noexcept { return metadata_; }
        const signal_metadata& metadata() const noexcept { return metadata_; }

        /// A handle on the (frames, channels) samples, for tensor mathematics. Writes reach the signal.
        tensor<float> data() { return samples_; }
        /// The same as a read-only view.
        tensor<float> data() const { return samples_.as_const(); }

        /// A view (frames) of one channel; it shares the samples.
        tensor<float> channel(std::size_t index);
        tensor<float> channel(std::size_t index) const;

        /// One sample; throws when (frame, channel) is outside the signal.
        float at(std::size_t frame, std::size_t channel = 0) const;

        /// The samples in interleaved order (a copy).
        std::vector<float> to_vector() const;

        /// Largest absolute sample over all channels.
        float peak() const;

        /// Deep copy: new samples.
        signal clone() const;

        // ---- operations: members forward to the free functions of processing/ ----------
        signal normalize(float peak = 1.0f) const;
        signal rescale(float new_min, float new_max) const;
        signal shift(std::ptrdiff_t offset, float fill = 0.0f) const;
        signal reverse() const;
        signal pad(std::size_t before, std::size_t after, float value = 0.0f) const;
        signal crop(std::size_t start, std::size_t length) const;
        signal window(window_type type = window_type::hann) const;
        signal mix(const signal& other, float gain = 1.0f, float other_gain = 1.0f) const;

        signal& normalize_inplace(float peak = 1.0f);
        signal& rescale_inplace(float new_min, float new_max);
        signal& shift_inplace(std::ptrdiff_t offset, float fill = 0.0f);
        signal& reverse_inplace();
        signal& window_inplace(window_type type = window_type::hann);

    private:
        signal(tensor<float> samples, std::size_t sample_rate);

        tensor<float> samples_;
        std::size_t frames_;
        std::size_t channels_;
        std::size_t sample_rate_;
        signal_metadata metadata_;
    };
}
