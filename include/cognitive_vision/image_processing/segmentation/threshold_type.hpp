#pragma once

#include <cognitive_vision/module.hpp>

/**
 * @file image_processing/segmentation/threshold_type.hpp
 * @brief How `threshold` treats the samples: `threshold_type`. (The enum alone: it needs no `image`.)
 */

namespace cognitive::vision::segmentation {
    enum class threshold_type {
        binary,       ///< x > t ? max_value : 0
        binary_inv,   ///< x > t ? 0 : max_value
        trunc,        ///< x > t ? t : x
        to_zero,      ///< x > t ? x : 0
        to_zero_inv   ///< x > t ? 0 : x
    };
}
