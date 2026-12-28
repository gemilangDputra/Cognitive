#include <algorithm>
#include <cmath>
#include <utility>

#include <cognitive/ops/extrema.hpp>
#include <cognitive/ops/matmul.hpp>
#include "image_processing/geometry/gather.hpp"
#include "image_processing/geometry/remap.hpp"
#include <cognitive_vision/image_processing/geometry/matrix.hpp>
#include <cognitive_vision/image_processing/geometry/rotate.hpp>
#include <cognitive_vision/image_processing/geometry/warp.hpp>

namespace cognitive::vision::detail {
    rotation_plan plan_rotation(std::size_t height, std::size_t width, double degrees, bool expand) {
        const double w = static_cast<double>(width), h = static_cast<double>(height);
        tensor<double> m = geometry::rotation_matrix({(w - 1.0) / 2.0, (h - 1.0) / 2.0}, degrees);
        if (!expand) return {m, height, width};

        // Where do the four corners of the picture (pixel edges) land? Bounding box via tensor mathematics.
        const tensor<double> corners({{-0.5, -0.5, 1.0}, {w - 0.5, -0.5, 1.0}, {w - 0.5, h - 0.5, 1.0}, {-0.5, h - 0.5, 1.0}});
        const tensor<double> moved = corners.matmul(m.transpose(0, 1).copy());   // (4, 2)
        const tensor<double> low = moved.min(0), high = moved.max(0);
        const double min_x = low.at({0}), min_y = low.at({1}), max_x = high.at({0}), max_y = high.at({1});
        const double new_w = std::max(1.0, std::ceil(max_x - min_x - 1e-6));
        const double new_h = std::max(1.0, std::ceil(max_y - min_y - 1e-6));

        // Move the bounding box so that its top-left corner is the top-left corner of the result.
        m = m + tensor<double>({{0.0, 0.0, -(min_x + 0.5)}, {0.0, 0.0, -(min_y + 0.5)}});
        return {m, static_cast<std::size_t>(new_h), static_cast<std::size_t>(new_w)};
    }
}

namespace cognitive::vision::geometry {
    image rotate(const image& img, double degrees, bool expand, interpolation method, border_mode border,
                 float border_value) {
        const detail::rotation_plan plan = detail::plan_rotation(img.height(), img.width(), degrees, expand);
        return warp_affine(img, plan.matrix, plan.height, plan.width, method, border, border_value);
    }

    image rotate90(const image& img, int quarter_turns) {
        const std::size_t h = img.height(), w = img.width();
        switch (((quarter_turns % 4) + 4) % 4) {
            case 1:   // counter-clockwise: the top-right corner goes to the top-left
                return detail::gather(img, w, h, [&](std::size_t y, std::size_t x) { return std::pair{x, w - 1 - y}; });
            case 2:
                return detail::gather(img, h, w, [&](std::size_t y, std::size_t x) { return std::pair{h - 1 - y, w - 1 - x}; });
            case 3:   // clockwise
                return detail::gather(img, w, h, [&](std::size_t y, std::size_t x) { return std::pair{h - 1 - x, y}; });
            default:
                return img.clone();
        }
    }
}
