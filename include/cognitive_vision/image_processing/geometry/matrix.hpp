#pragma once

#include <array>

#include <cognitive/tensor/core.hpp>
#include <cognitive_vision/module.hpp>

/**
 * @file image_processing/geometry/matrix.hpp
 * @brief Transform matrices: `point`, `rotation_matrix`, `affine_transform`, `perspective_transform`.
 *
 * Coordinates: x grows to the right, y grows downwards, the centre of the top-left
 * pixel is (0, 0). A transform matrix maps source coordinates to destination
 * coordinates (like OpenCV's `getRotationMatrix2D`, `getAffineTransform`, `getPerspectiveTransform`).
 * Matrices are `tensor<double>`: (2, 3) for affine, (3, 3) for perspective. They can be combined with
 * ordinary tensor mathematics (`matmul` from `<cognitive/ops/matmul.hpp>`, `inv`, ...) and are applied
 * by `warp.hpp`.
 *
 * Angles are in degrees; a positive angle turns the picture counter-clockwise.
 */

namespace cognitive::vision::geometry {
    struct point {
        double x = 0.0;
        double y = 0.0;
    };

    /// 2x3 matrix that rotates by `degrees` around `center` and scales by `scale` (OpenCV's
    /// `getRotationMatrix2D`).
    tensor<double> rotation_matrix(point center, double degrees, double scale = 1.0);

    /// 2x3 matrix that maps the three `src` points to the three `dst` points. The points must not lie
    /// on one line (E0912).
    tensor<double> affine_transform(const std::array<point, 3>& src, const std::array<point, 3>& dst);

    /// 3x3 matrix that maps the four `src` points to the four `dst` points (the 8x8 linear system is
    /// solved with `tensor::solve`). No three points may lie on one line (E0912).
    tensor<double> perspective_transform(const std::array<point, 4>& src, const std::array<point, 4>& dst);
}
