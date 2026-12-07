#pragma once

#include <cstddef>

#include <cognitive/tensor/core.hpp>
#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/module.hpp>
#include <cognitive_vision/image/border.hpp>

/**
 * @file image_processing/filter/linear.hpp
 * @brief Linear filtering with your own kernel: `filter_2d`, `filter_separable`.
 *
 * Filters work on every channel separately. A filter with window size `k` reads `k / 2` pixels
 * beyond each edge; the `border_mode` says what is there. They are sums of shifted views of the
 * padded image weighted by the kernel, so they are plain tensor arithmetic.
 */

namespace cognitive::vision::filter {
    /// Correlation with a 2-d kernel (odd height and width): `out(y, x) = sum k(i, j) * in(y + i - ky, x + j - kx)`.
    /// The kernel is not flipped (OpenCV's `filter2D`); this makes no difference for symmetric kernels.
    image filter_2d(const image& img, const tensor<float>& kernel, border_mode border = border_mode::reflect,
                    float border_value = 0.0f);

    /// A filter whose kernel is the outer product of `kernel_y` (columns) and `kernel_x` (rows): two 1-d
    /// passes instead of one 2-d pass. Both kernels must be 1-d with an odd length.
    image filter_separable(const image& img, const tensor<float>& kernel_x, const tensor<float>& kernel_y,
                           border_mode border = border_mode::reflect, float border_value = 0.0f);

    // ---- in place ------------------------------------------------------------------------------
    // The result is written into the pixels of `img` (same size, same channels), so every copy of
    // that handle sees it; `img` is returned for chaining. Pointwise operations need no extra
    // memory, the others compute into one temporary first.
    image& filter_2d_inplace(image& img, const tensor<float>& kernel, border_mode border = border_mode::reflect, float border_value = 0.0f);
    image& filter_separable_inplace(image& img, const tensor<float>& kernel_x, const tensor<float>& kernel_y, border_mode border = border_mode::reflect, float border_value = 0.0f);
}
