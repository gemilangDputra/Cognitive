#pragma once

#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/module.hpp>
#include <cognitive_vision/image_processing/segmentation/threshold_type.hpp>

/**
 * @file image_processing/segmentation/threshold.hpp
 * @brief Splitting a picture by one value: `threshold`, `otsu_threshold`.
 */

namespace cognitive::vision::segmentation {
    /// Compares every sample with `thresh` (any channel count; the channels are independent).
    image threshold(const image& img, double thresh, double max_value = 255.0,
                    threshold_type type = threshold_type::binary);

    /// Otsu's threshold of a 1-channel image: the value that best separates two intensity groups (by
    /// maximising the variance between them over the 256-bin histogram of the rounded, clamped samples).
    /// Use it as `threshold(img, otsu_threshold(img))`.
    double otsu_threshold(const image& gray);

    // ---- in place ------------------------------------------------------------------------------
    // The result is written into the pixels of `img` (same size, same channels), so every copy of
    // that handle sees it; `img` is returned for chaining. Pointwise operations need no extra
    // memory, the others compute into one temporary first.
    image& threshold_inplace(image& img, double thresh, double max_value = 255.0, threshold_type type = threshold_type::binary);
}
