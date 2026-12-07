#pragma once

#include <cstddef>
#include <string_view>

#include <cognitive_vision/module.hpp>

/**
 * @file video/pixel_format.hpp
 * @brief How the bytes of a video frame are arranged: `pixel_format`.
 */

namespace cognitive::vision::video {
    /// How the bytes of a frame are arranged: one byte per sample, rows packed one after the other.
    enum class pixel_format {
        gray8,    ///< 1 byte per pixel
        rgb24,    ///< R, G, B
        rgba32    ///< R, G, B, A
    };

    /// Samples per pixel: 1, 3 or 4.
    constexpr std::size_t channels_of(pixel_format format) noexcept {
        switch (format) {
            case pixel_format::gray8:  return 1;
            case pixel_format::rgb24:  return 3;
            case pixel_format::rgba32: return 4;
        }
        return 0;
    }

    constexpr std::string_view to_string(pixel_format format) noexcept {
        switch (format) {
            case pixel_format::gray8:  return "gray8";
            case pixel_format::rgb24:  return "rgb24";
            case pixel_format::rgba32: return "rgba32";
        }
        return "unknown";
    }
}
