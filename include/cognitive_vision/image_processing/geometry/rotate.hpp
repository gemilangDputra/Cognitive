#pragma once

#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/module.hpp>
#include <cognitive_vision/image/border.hpp>
#include <cognitive_vision/image_processing/geometry/interpolation.hpp>

/**
 * @file image_processing/geometry/rotate.hpp
 * @brief Turning a picture: `rotate` (any angle) and `rotate90` (exact quarter turns).
 *
 * Angles are in degrees; a positive angle turns the picture counter-clockwise.
 */

namespace cognitive::vision::geometry {
    /// Rotates around the centre of the picture. With `expand` the result is as large as needed to keep
    /// every corner, otherwise it keeps the size of the input and the corners are cut off.
    image rotate(const image& img, double degrees, bool expand = false,
                 interpolation method = interpolation::bilinear,
                 border_mode border = border_mode::constant, float border_value = 0.0f);

    /// Exact rotation by multiples of 90 degrees (positive: counter-clockwise; any integer, taken
    /// modulo 4). A quarter turn swaps height and width.
    image rotate90(const image& img, int quarter_turns = 1);

    // ---- in place ------------------------------------------------------------------------------
    // The result is written into the pixels of `img` (same size, same channels), so every copy of
    // that handle sees it; `img` is returned for chaining. Pointwise operations need no extra
    // memory, the others compute into one temporary first.
    image& rotate_inplace(image& img, double degrees, interpolation method = interpolation::bilinear, border_mode border = border_mode::constant, float border_value = 0.0f);
}
