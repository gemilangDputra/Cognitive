#pragma once

#include <cstdint>

#include <cognitive_vision/module.hpp>

/**
 * @file video/load_options.hpp
 * @brief `load_options`: which frames of a video `load_video` brings into memory.
 */

namespace cognitive::vision::video {
    /// Frames `first`, `first + step`, `first + 2 * step`, ... up to `count` of them. The default is the
    /// whole video. Only the frames asked for are kept (and converted); the others are decoded and dropped.
    struct load_options {
        /// Index (0-based) of the first frame to keep. At least 0.
        std::int64_t first = 0;
        /// How many frames to keep at most; -1 means up to the end of the video.
        std::int64_t count = -1;
        /// Keep every `step`-th frame (1 = all of them). At least 1.
        std::int64_t step = 1;

        bool operator==(const load_options&) const = default;
    };
}
