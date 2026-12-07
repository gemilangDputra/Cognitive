#pragma once

#include <cstddef>

#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/module.hpp>
#include <cognitive_vision/image/border.hpp>

/**
 * @file image_processing/filter/blur.hpp
 * @brief Smoothing: box, Gaussian, median and bilateral blur.
 *
 * Filters work on every channel separately (the bilateral filter looks at all channels together
 * to decide which neighbours are similar). A filter with window size `k` reads `k / 2` pixels
 * beyond each edge; the `border_mode` says what is there. `median_blur` needs a sort per pixel and
 * works on the raw samples.
 */

namespace cognitive::vision::filter {
    /// Mean of a `ksize` x `ksize` window (`ksize` odd).
    image box_blur(const image& img, std::size_t ksize, border_mode border = border_mode::reflect);

    /// Gaussian smoothing. `ksize` must be odd; `ksize` 0 means "derive it from sigma" (`2 * ceil(3 sigma) + 1`).
    /// `sigma <= 0` means "derive it from ksize" (see `gaussian_kernel`); both 0 is an error (E0907).
    image gaussian_blur(const image& img, std::size_t ksize, double sigma = 0.0,
                        border_mode border = border_mode::reflect);

    /// Median of a `ksize` x `ksize` window per channel (`ksize` odd): removes salt-and-pepper noise and
    /// keeps edges. Pixels beyond the edge are reflected.
    image median_blur(const image& img, std::size_t ksize);

    /// Edge-preserving smoothing: each pixel becomes the average of the pixels within `diameter / 2`
    /// pixels, weighted by distance in space (`sigma_space`) and by colour difference (`sigma_color`, the
    /// sum of absolute channel differences, as OpenCV does). `diameter` 0 derives the window from
    /// `sigma_space`. Both sigmas must be greater than 0 (E0907).
    image bilateral_filter(const image& img, std::size_t diameter = 5, double sigma_color = 50.0,
                           double sigma_space = 50.0, border_mode border = border_mode::reflect);

    // ---- in place ------------------------------------------------------------------------------
    // The result is written into the pixels of `img` (same size, same channels), so every copy of
    // that handle sees it; `img` is returned for chaining. Pointwise operations need no extra
    // memory, the others compute into one temporary first.
    image& box_blur_inplace(image& img, std::size_t ksize, border_mode border = border_mode::reflect);
    image& gaussian_blur_inplace(image& img, std::size_t ksize, double sigma = 0.0, border_mode border = border_mode::reflect);
    image& median_blur_inplace(image& img, std::size_t ksize);
    image& bilateral_filter_inplace(image& img, std::size_t diameter = 5, double sigma_color = 50.0, double sigma_space = 50.0, border_mode border = border_mode::reflect);
}
