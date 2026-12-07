#pragma once

#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/module.hpp>
#include <cognitive_vision/image/border.hpp>
#include <cognitive_vision/image_processing/geometry/interpolation.hpp>

/**
 * @file image_processing/geometry/translate.hpp
 * @brief Moving a picture inside its frame: `translate`.
 */

namespace cognitive::vision::geometry {
    /// Shifts the picture by (`dx`, `dy`) pixels (positive: right, down); the size stays the same and
    /// the uncovered area follows the `border` rule.
    image translate(const image& img, double dx, double dy, interpolation method = interpolation::bilinear,
                    border_mode border = border_mode::constant, float border_value = 0.0f);

    // ---- in place ------------------------------------------------------------------------------
    // The result is written into the pixels of `img` (same size, same channels), so every copy of
    // that handle sees it; `img` is returned for chaining. Pointwise operations need no extra
    // memory, the others compute into one temporary first.
    image& translate_inplace(image& img, double dx, double dy, interpolation method = interpolation::bilinear, border_mode border = border_mode::constant, float border_value = 0.0f);
}
