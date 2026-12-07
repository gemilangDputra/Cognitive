#pragma once

#include <cstddef>

#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/module.hpp>
#include <cognitive_vision/image_processing/geometry/interpolation.hpp>

/**
 * @file image_processing/geometry/resize.hpp
 * @brief Changing the size of a picture: `resize` and `scale`.
 */

namespace cognitive::vision::geometry {
    /// New size `height` x `width`. Samples are taken at pixel centres, so the picture is not shifted.
    /// For large reductions blur first (`gaussian_blur`) to avoid aliasing: this does not average areas.
    image resize(const image& img, std::size_t height, std::size_t width,
                 interpolation method = interpolation::bilinear);

    /// Resize by factors: the new size is `round(height * fy)` x `round(width * fx)`.
    image scale(const image& img, double fx, double fy, interpolation method = interpolation::bilinear);

    /// The same factor in both directions.
    image scale(const image& img, double factor, interpolation method = interpolation::bilinear);
}
