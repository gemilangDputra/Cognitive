#pragma once

#include <cstddef>
#include <vector>

#include <cognitive_vision/image/border_mode.hpp>
#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/image_processing/feature/types.hpp>
#include <cognitive_vision/module.hpp>

/**
 * @file image_processing/feature/harris.hpp
 * @brief Corner detection: Harris and Shi-Tomasi (`harris_response`, `harris_corners`, ...).
 *
 * Both look at the structure tensor of the picture: the Sobel gradients `gx`, `gy` (of the grayscale
 * image, scaled to about [-1, 1]) give the products `gx*gx`, `gy*gy`, `gx*gy`, which are averaged over a
 * `block_size` x `block_size` window (a `box_blur`). With the averaged products `a`, `b`, `c`:
 *
 *   Harris       R = (a*b - c*c) - k * (a + b)^2
 *   Shi-Tomasi   R = the smaller eigenvalue of [a c; c b]
 *
 * `R` is large where the gradient changes in two directions (a corner), negative or small on an edge
 * (Harris) and near 0 on flat areas. `*_response` returns `R` as a 1-channel image; `*_corners` thins it:
 * the local maxima above `quality_level * max(R)`, strongest first, no two closer than `min_distance`.
 * Colour input is converted to gray first. Smooth noisy pictures first (`gaussian_blur`).
 */

namespace cognitive::vision::feature {
    /// The Harris response `R` per pixel (1 channel, can be negative). `block_size` odd; `k >= 0` (usually 0.04 to 0.06).
    image harris_response(const image& img, std::size_t block_size = 3, double k = 0.04,
                          border_mode border = border_mode::reflect);

    /// The Shi-Tomasi response (smaller eigenvalue) per pixel (1 channel, never negative).
    image shi_tomasi_response(const image& img, std::size_t block_size = 3, border_mode border = border_mode::reflect);

    /// Harris corners, strongest first. `params.quality_level` must be in (0, 1] (E0907).
    std::vector<corner> harris_corners(const image& img, const corner_params& params = {});

    /// Shi-Tomasi corners ("good features to track"), strongest first; `params.k` is not used.
    std::vector<corner> shi_tomasi_corners(const image& img, const corner_params& params = {});
}
