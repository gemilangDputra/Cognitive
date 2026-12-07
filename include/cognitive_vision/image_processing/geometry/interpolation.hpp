#pragma once

#include <cognitive_vision/module.hpp>

/**
 * @file image_processing/geometry/interpolation.hpp
 * @brief How a sample between two pixels is computed: `interpolation`.
 *
 * Used by resize, scale, translate, rotate and the warps.
 */

namespace cognitive::vision::geometry {
    enum class interpolation {
        nearest,    ///< the closest pixel: fast, blocky
        bilinear,   ///< the 4 neighbours, weighted: the default
        bicubic     ///< the 16 neighbours (Catmull-Rom): sharper, may overshoot slightly
    };
}
