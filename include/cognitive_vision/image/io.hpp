#pragma once

#include <string>

#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/module.hpp>

/**
 * @file image/io.hpp
 * @brief Reading and writing image files (PNG, JPEG, BMP, TGA) through stb_image.
 */

namespace cognitive::vision {
    /// Reads a file. `channels` 0 keeps the file's own count (1 gray, 3 RGB, 4 RGBA; a gray+alpha
    /// file becomes RGBA); 1, 3 and 4 convert to that count. Throws `std::runtime_error` (E0918)
    /// when the file cannot be read or decoded, and `std::invalid_argument` (E0903) for any other
    /// `channels`.
    image load_image(const std::string& path, std::size_t channels = 0);

    /// Writes `img` (1, 3 or 4 channels) as the format given by the extension: .png, .jpg / .jpeg,
    /// .bmp, .tga. `jpeg_quality` (1 to 100) applies to JPEG only. Samples are rounded and clamped
    /// to [0, 255].
    void save_image(const image& img, const std::string& path, int jpeg_quality = 90);
}
