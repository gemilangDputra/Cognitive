#pragma once

#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/module.hpp>

/**
 * @file image_processing/geometry/flip.hpp
 * @brief Mirroring a picture: `flip_horizontal`, `flip_vertical`.
 */

namespace cognitive::vision::geometry {
    /// Mirrors left to right.
    image flip_horizontal(const image& img);

    /// Mirrors top to bottom.
    image flip_vertical(const image& img);

    // ---- in place ------------------------------------------------------------------------------
    // The result is written into the pixels of `img` (same size, same channels), so every copy of
    // that handle sees it; `img` is returned for chaining. Pointwise operations need no extra
    // memory, the others compute into one temporary first.
    image& flip_horizontal_inplace(image& img);
    image& flip_vertical_inplace(image& img);
}
