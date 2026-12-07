#pragma once

#include <cstddef>

#include <cognitive/tensor/core.hpp>
#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/module.hpp>
#include <cognitive_vision/image/border.hpp>
#include <cognitive_vision/image_processing/geometry/interpolation.hpp>

/**
 * @file image_processing/geometry/warp.hpp
 * @brief Applying a transform matrix to a picture: `warp_affine`, `warp_perspective`.
 *
 * The matrices come from `matrix.hpp` (or are built by hand). A warp inverts the matrix with
 * `tensor::inv()` and evaluates the mapping of all pixels with tensor arithmetic. The other
 * geometry operations (resize, rotate, translate) are built on these.
 */

namespace cognitive::vision::geometry {
    /// Applies a 2x3 affine matrix (source -> destination); the result has `out_height` x `out_width`
    /// pixels. Destination pixels whose source lies outside the image take the `border` rule.
    image warp_affine(const image& img, const tensor<double>& matrix, std::size_t out_height,
                      std::size_t out_width, interpolation method = interpolation::bilinear,
                      border_mode border = border_mode::constant, float border_value = 0.0f);

    /// The same with a 3x3 perspective matrix (the divisor of the homogeneous coordinate is applied).
    image warp_perspective(const image& img, const tensor<double>& matrix, std::size_t out_height,
                           std::size_t out_width, interpolation method = interpolation::bilinear,
                           border_mode border = border_mode::constant, float border_value = 0.0f);
}
