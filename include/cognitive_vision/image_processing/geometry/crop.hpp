#pragma once

#include <cstddef>

#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/module.hpp>

/**
 * @file image_processing/geometry/crop.hpp
 * @brief Cutting a region out of a picture: `crop`.
 */

namespace cognitive::vision::geometry {
    /// The `height` x `width` region whose top-left pixel is (`y`, `x`); a copy. The region must lie
    /// inside the image (E0905).
    image crop(const image& img, std::size_t y, std::size_t x, std::size_t height, std::size_t width);
}
