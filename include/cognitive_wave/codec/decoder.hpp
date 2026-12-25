#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <string>

#include <cognitive_wave/codec/options.hpp>
#include <cognitive_wave/signal/signal.hpp>

/**
 * @file codec/decoder.hpp
 * @brief Reading audio files with libsndfile.
 *
 * Integer formats are scaled to [-1, 1]; floating point files keep their values.
 *
 *     wave::audio_decoder in("long.flac");
 *     while (auto block = in.read(4096)) process(*block);
 */

namespace cognitive::wave {
    class audio_decoder {
    public:
        /// Throws `std::runtime_error` (E1209) when the file cannot be opened or is not audio.
        explicit audio_decoder(const std::string& path);
        ~audio_decoder();
        audio_decoder(audio_decoder&&) noexcept;
        audio_decoder& operator=(audio_decoder&&) noexcept;
        audio_decoder(const audio_decoder&) = delete;
        audio_decoder& operator=(const audio_decoder&) = delete;

        const audio_info& info() const noexcept;
        const signal_metadata& metadata() const noexcept;

        /// The next block of at most `max_frames` (at least 1) frames; empty at the end.
        std::optional<signal> read(std::size_t max_frames);
        /// Everything that is left. Throws (E1201) when nothing is left.
        signal read_all();

    private:
        struct impl;
        std::unique_ptr<impl> impl_;
    };

    /// Reads a whole file.
    signal load_audio(const std::string& path);
}
