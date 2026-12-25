#pragma once

// Mapping of encoder_options to a libsndfile format word (private).

#include <string>

#include <cognitive_wave/codec/options.hpp>

namespace cognitive::wave::detail {
    struct format_choice {
        int format;          ///< SF_FORMAT_<container> | SF_FORMAT_<encoding>
        bool lossy;
        bool floating;       ///< keeps values outside [-1, 1]
    };

    /// Throws E1210 for an unknown extension or an encoding the container cannot hold.
    format_choice choose_format(const std::string& path, const encoder_options& options,
                                int sample_rate, int channels);
}
