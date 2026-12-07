#pragma once

#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/module.hpp>

/**
 * @file image_processing/segmentation/mask.hpp
 * @brief Using a mask: `apply_mask`.
 *
 * A *mask* is a 1-channel image that holds 255 where a pixel is selected and 0 elsewhere.
 */

namespace cognitive::vision::segmentation {
    /// `img * mask` with the mask clamped to [0, 1]: a mask value of 1 or more (255) keeps the pixel, 0 removes it,
    /// values in between blend. The mask has 1 channel (or as many as `img`) and
    /// the same size.
    image apply_mask(const image& img, const image& mask);

    // ---- in place ------------------------------------------------------------------------------
    // The result is written into the pixels of `img` (same size, same channels), so every copy of
    // that handle sees it; `img` is returned for chaining. Pointwise operations need no extra
    // memory, the others compute into one temporary first.
    image& apply_mask_inplace(image& img, const image& mask);
}
