#pragma once

#include <vector>

#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/module.hpp>
#include <cognitive_vision/image_processing/segmentation/hsv_range.hpp>

/**
 * @file image_processing/segmentation/color_range.hpp
 * @brief Selecting pixels by colour: `in_range`, `hsv_range`, `segment_hsv`.
 *
 * A *mask* is a 1-channel image that holds 255 where a pixel is selected and 0 elsewhere.
 */

namespace cognitive::vision::segmentation {
    /// Mask of the pixels whose every channel lies in [`lower[c]`, `upper[c]`]. Both bound lists need one
    /// value per channel (E0915) and `lower[c] <= upper[c]` (E0913).
    image in_range(const image& img, const std::vector<float>& lower, const std::vector<float>& upper);

    /// Mask of the pixels of an RGB image whose colour lies in `range`.
    image segment_hsv(const image& rgb, const hsv_range& range);
}
