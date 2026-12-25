#pragma once

#include <cstddef>
#include <optional>
#include <string>

#include <cognitive_wave/module.hpp>

/**
 * @file codec/options.hpp
 * @brief File formats, sample formats and the description of an audio file.
 */

namespace cognitive::wave {
    /// `automatic`: from the extension (.wav .flac .ogg .opus .mp3 .aif .aiff .au .caf).
    /// Which formats work depends on how libsndfile was built.
    enum class audio_format { automatic, wav, flac, ogg, opus, mp3, aiff, au, caf };

    /// `automatic`: the codec of the format (ogg: Vorbis, opus: Opus, mp3: layer III), otherwise 16-bit PCM.
    enum class sample_format { automatic, pcm_16, pcm_24, pcm_32, float32, float64 };

    struct encoder_options {
        audio_format format = audio_format::automatic;
        sample_format samples = sample_format::automatic;
        /// 0 (smallest) to 1 (best), for the lossy formats only.
        std::optional<double> quality{};
    };

    struct audio_info {
        std::size_t sample_rate = 0;
        std::size_t channels = 0;
        /// As the file header says; for some compressed formats only an estimate.
        std::size_t frames = 0;
        std::string format;    ///< container, as libsndfile names it
        std::string encoding;  ///< sample encoding, as libsndfile names it
    };
}
