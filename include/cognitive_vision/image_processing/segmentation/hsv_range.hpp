#pragma once

#include <cognitive_vision/module.hpp>

/**
 * @file image_processing/segmentation/hsv_range.hpp
 * @brief A colour as a range in HSV: `hsv_range`. (The struct alone: it needs no `image`.)
 */

namespace cognitive::vision::segmentation {
    /// A colour as a range in HSV (units as in color/color_space.hpp). `hue_min > hue_max` means the range
    /// wraps around 360 (for red: 340 to 20).
    struct hsv_range {
        float hue_min = 0.0f;
        float hue_max = 360.0f;
        float saturation_min = 0.0f;
        float saturation_max = 1.0f;
        float value_min = 0.0f;
        float value_max = 1.0f;
    };
}
