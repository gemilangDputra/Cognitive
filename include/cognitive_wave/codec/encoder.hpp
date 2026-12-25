#pragma once

#include <cstddef>
#include <memory>
#include <string>

#include <cognitive_wave/codec/options.hpp>
#include <cognitive_wave/signal/signal.hpp>

/**
 * @file codec/encoder.hpp
 * @brief Writing audio files with libsndfile, all at once or block by block.
 *
 * For every format except floating point PCM, samples outside [-1, 1] are clipped (W1253).
 */

namespace cognitive::wave {
    class audio_encoder {
    public:
        /// Creates the file. An unsupported format throws `std::invalid_argument` (E1210) before
        /// anything is written; a file that cannot be created throws `std::runtime_error` (E1209).
        audio_encoder(const std::string& path, std::size_t sample_rate, std::size_t channels,
                      const encoder_options& options = {}, const signal_metadata& metadata = {});
        /// Finishes the file; errors are swallowed there, so call `close()` to learn about them.
        ~audio_encoder();
        audio_encoder(audio_encoder&&) noexcept;
        audio_encoder& operator=(audio_encoder&&) noexcept;
        audio_encoder(const audio_encoder&) = delete;
        audio_encoder& operator=(const audio_encoder&) = delete;

        /// Appends a block; its sample rate and channel count must match (E1206, E1207).
        void write(const signal& block);
        void close();

    private:
        struct impl;
        std::unique_ptr<impl> impl_;
    };

    /// Writes `input` and its metadata.
    void save_audio(const signal& input, const std::string& path, const encoder_options& options = {});
}
