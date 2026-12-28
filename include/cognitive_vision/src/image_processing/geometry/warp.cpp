#include <algorithm>
#include <cmath>
#include <string_view>

#include <cognitive/geometry/text.hpp>
#include <cognitive/log/report.hpp>
#include <cognitive/ops/linalg.hpp>
#include "image_processing/geometry/remap.hpp"
#include <cognitive_vision/image_processing/geometry/warp.hpp>

namespace cognitive::vision::geometry {
    namespace {
        using detail::inverse_map;

        /// 3x3 matrix from a (2,3) or (3,3) transform; `perspective` says which one is allowed.
        tensor<double> as_3x3(const tensor<double>& m, bool perspective, std::string_view where) {
            const shape_t want = perspective ? shape_t{3, 3} : shape_t{2, 3};
            if (m.shape() != want) log::raise<log::code::transform_shape>(where, shape_text(m.shape()));
            double v[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 1}};
            for (std::size_t i = 0; i < want[0]; ++i)
                for (std::size_t j = 0; j < 3; ++j) v[i][j] = m.at({i, j});
            return tensor<double>({{v[0][0], v[0][1], v[0][2]}, {v[1][0], v[1][1], v[1][2]}, {v[2][0], v[2][1], v[2][2]}});
        }

        /// Inverse of a 3x3 transform as the 9 coefficients of an `inverse_map`.
        inverse_map invert_transform(const tensor<double>& m3, bool perspective) {
            const double det = m3.det().item();
            double scale = 0.0;
            for (std::size_t i = 0; i < 3; ++i)
                for (std::size_t j = 0; j < 3; ++j) scale = std::max(scale, std::fabs(m3.at({i, j})));
            if (!std::isfinite(det) || std::fabs(det) <= 1e-12 * std::max(1.0, scale * scale * scale)) {
                log::raise<log::code::transform_singular>("warp");
            }
            const tensor<double> inv = m3.inv();
            inverse_map map{};
            for (std::size_t i = 0; i < 3; ++i)
                for (std::size_t j = 0; j < 3; ++j) map.a[3 * i + j] = inv.at({i, j});
            map.perspective = perspective;
            return map;
        }
    }
}

namespace cognitive::vision::detail {
    inverse_map warp_map(const tensor<double>& matrix, bool perspective, std::string_view where) {
        return geometry::invert_transform(geometry::as_3x3(matrix, perspective, where), perspective);
    }
}

namespace cognitive::vision::geometry {
    image warp_affine(const image& img, const tensor<double>& matrix, std::size_t out_height, std::size_t out_width,
                      interpolation method, border_mode border, float border_value) {
        const inverse_map map = detail::warp_map(matrix, false, "warp_affine()");
        return detail::remap(img, map, out_height, out_width, method, border, border_value);
    }

    image warp_perspective(const image& img, const tensor<double>& matrix, std::size_t out_height,
                           std::size_t out_width, interpolation method, border_mode border, float border_value) {
        const inverse_map map = detail::warp_map(matrix, true, "warp_perspective()");
        return detail::remap(img, map, out_height, out_width, method, border, border_value);
    }
}
