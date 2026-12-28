#pragma once

// Private to the geometry sources: the one routine every warp, resize and translate goes through.

#include <cstddef>
#include <string_view>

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


    /// What `rotate` does, for both devices: the source -> destination matrix and the size of the result.
    struct rotation_plan {
        tensor<double> matrix;
        std::size_t height, width;
    };
    rotation_plan plan_rotation(std::size_t height, std::size_t width, double degrees, bool expand);

    /// The inverse map of a 2x3 affine (or 3x3 perspective) source -> destination matrix, checked.
    inverse_map warp_map(const tensor<double>& matrix, bool perspective, std::string_view where);

    /// Resamples `src` into an `out_h` x `out_w` image with the inverse map (destination -> source).
    image remap(const image& src, const inverse_map& map, std::size_t out_h, std::size_t out_w,
                geometry::interpolation method, border_mode border, float border_value);
}
