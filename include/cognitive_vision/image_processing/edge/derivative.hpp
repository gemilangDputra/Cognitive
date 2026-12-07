#pragma once

#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/module.hpp>
#include <cognitive_vision/image/border.hpp>
#include <cognitive_vision/image_processing/edge/laplacian_kernel.hpp>

/**
 * @file image_processing/edge/derivative.hpp
 * @brief Image derivatives: Sobel, Scharr, Laplacian (also of Gaussian), gradient magnitude and direction.
 *
 * The derivative filters keep the channel count of the input and the 0..255 scale of the samples,
 * so their output is signed and can reach well beyond 255 (a Sobel derivative of a black/white edge
 * is 1020). Smooth noisy pictures first (`gaussian_blur`) for cleaner edges.
 */

namespace cognitive::vision::edge {
    /// Horizontal Sobel derivative (3x3): positive where intensity grows to the right.
    image sobel_x(const image& img, border_mode border = border_mode::reflect);

    /// Vertical Sobel derivative (3x3): positive where intensity grows downwards.
    image sobel_y(const image& img, border_mode border = border_mode::reflect);

    /// Scharr derivatives (3x3, better rotational symmetry than Sobel).
    image scharr_x(const image& img, border_mode border = border_mode::reflect);
    image scharr_y(const image& img, border_mode border = border_mode::reflect);

    /// Second derivative with the 4-neighbour kernel `[0 1 0; 1 -4 1; 0 1 0]`.
    image laplacian(const image& img, border_mode border = border_mode::reflect);

    /// Second derivative with the chosen kernel (`laplacian_kernel::eight_neighbour` also sees diagonals).
    image laplacian(const image& img, laplacian_kernel kind, border_mode border = border_mode::reflect);

    /// Laplacian of Gaussian: smooth with `gaussian_blur(ksize, sigma)` (`ksize` 0 derives it from sigma),
    /// then `laplacian`. Zero crossings mark blobs and edges; much less noisy than the plain Laplacian.
    image laplacian_of_gaussian(const image& img, std::size_t ksize = 0, double sigma = 1.4,
                                border_mode border = border_mode::reflect);

    /// `sqrt(gx^2 + gy^2)` per sample; both images need the same size and channel count.
    image gradient_magnitude(const image& gx, const image& gy);

    /// `atan2(gy, gx)` per sample in degrees, (-180, 180]: 0 = intensity grows to the right, 90 = downwards
    /// (y points down). Both images need the same size and channel count.
    image gradient_direction(const image& gx, const image& gy);

    /// Strength of the edges: the magnitude of the Sobel derivatives.
    image sobel(const image& img, border_mode border = border_mode::reflect);

    /// The same with the Scharr derivatives (better rotational symmetry; about 4 times larger values).
    image scharr(const image& img, border_mode border = border_mode::reflect);

    // ---- in place ------------------------------------------------------------------------------
    // The result is written into the pixels of `img` (same size, same channels), so every copy of
    // that handle sees it; `img` is returned for chaining. Pointwise operations need no extra
    // memory, the others compute into one temporary first.
    image& sobel_x_inplace(image& img, border_mode border = border_mode::reflect);
    image& sobel_y_inplace(image& img, border_mode border = border_mode::reflect);
    image& scharr_x_inplace(image& img, border_mode border = border_mode::reflect);
    image& scharr_y_inplace(image& img, border_mode border = border_mode::reflect);
    image& sobel_inplace(image& img, border_mode border = border_mode::reflect);
    image& scharr_inplace(image& img, border_mode border = border_mode::reflect);
    image& laplacian_inplace(image& img, border_mode border = border_mode::reflect);
    image& laplacian_inplace(image& img, laplacian_kernel kind, border_mode border = border_mode::reflect);
    image& laplacian_of_gaussian_inplace(image& img, std::size_t ksize = 0, double sigma = 1.4, border_mode border = border_mode::reflect);
}
