#pragma once

// The libsndfile side of the codec (private): handle ownership and metadata strings.

#include <memory>
#include <string>
#include <utility>

#include <sndfile.h>

#include <cognitive_wave/signal/metadata.hpp>

namespace cognitive::wave::detail {
    struct sndfile_close {
        void operator()(SNDFILE* file) const noexcept { sf_close(file); }
    };
    using sndfile_handle = std::unique_ptr<SNDFILE, sndfile_close>;

    /// Frames moved per libsndfile call (some encoders crash on very large single writes).
    inline constexpr std::size_t io_block_frames = 4096;

    inline constexpr std::pair<int, std::string signal_metadata::*> metadata_fields[] = {
        {SF_STR_TITLE, &signal_metadata::title},     {SF_STR_ARTIST, &signal_metadata::artist},
        {SF_STR_ALBUM, &signal_metadata::album},     {SF_STR_COMMENT, &signal_metadata::comment},
        {SF_STR_DATE, &signal_metadata::date},
    };
}
