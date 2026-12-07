#pragma once

#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/module.hpp>

/**
 * @file image_processing/edge/canny.hpp
 * @brief The Canny edge detector: `canny`.
 */

namespace cognitive::vision::edge {
    /**
     * @brief Canny edge detector. Returns a 1-channel mask: 255 on edges, 0 elsewhere.
     *
     * Colour input is converted to gray first. Steps: Sobel gradient, thinning to one pixel
     * (non-maximum suppression across the gradient direction), then hysteresis: pixels above
     * `high_threshold` are edges, pixels above `low_threshold` are edges when they connect to one.
     * The strength is `|gx| + |gy|`, or `sqrt(gx^2 + gy^2)` with `l2_gradient`. The thresholds
     * are on that scale (typical: 50 to 150 for low, 2 to 3 times that for high). The picture is
     * not smoothed here; call `gaussian_blur` before for noisy input.
     */
    image canny(const image& img, double low_threshold, double high_threshold, bool l2_gradient = false);
}
