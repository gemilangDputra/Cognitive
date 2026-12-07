#pragma once

// Private to the geometry sources: the one routine every warp, resize and translate goes through.

#include <cstddef>

#include <cognitive_vision/image/border.hpp>
#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/image_processing/geometry/interpolation.hpp>

namespace cognitive::vision::detail {
    /// Inverse mapping destination -> source: sx = (a0 x + a1 y + a2) / d, sy = (a3 x + a4 y + a5) / d,
    /// d = a6 x + a7 y + a8 (d = 1 for affine maps).
    struct inverse_map {
        double a[9];
        bool perspective;
    };


    /// Resamples `src` into an `out_h` x `out_w` image with the inverse map (destination -> source).
    image remap(const image& src, const inverse_map& map, std::size_t out_h, std::size_t out_w,
                geometry::interpolation method, border_mode border, float border_value);
}
