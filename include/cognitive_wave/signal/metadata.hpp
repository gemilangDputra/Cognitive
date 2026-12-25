#pragma once

#include <string>

#include <cognitive_wave/module.hpp>

/**
 * @file signal/metadata.hpp
 * @brief Descriptive text carried by a signal and written to / read from audio files.
 *
 * The technical facts (sample rate, frames, channels) are part of `signal` itself.
 */

namespace cognitive::wave {
    /// Empty fields are not written. Which fields survive a round trip depends on the file format.
    struct signal_metadata {
        std::string title;
        std::string artist;
        std::string album;
        std::string comment;
        std::string date;

        bool operator==(const signal_metadata&) const = default;
    };
}
