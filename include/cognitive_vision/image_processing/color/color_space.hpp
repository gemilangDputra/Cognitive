#pragma once

#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/module.hpp>

/**
 * @file image_processing/color/color_space.hpp
 * @brief Colour spaces: grayscale, gray to RGB, RGB <-> HSV.
 *
 * Colour images are RGB (channel 0 = red) on the 0 to 255 scale. HSV images use
 * the units of OpenCV's floating point HSV: hue in degrees [0, 360), saturation
 * and value in [0, 1]. An HSV image is for computing, not for showing or saving.
 */

namespace cognitive::vision::color {
    /// 1 channel: a copy. 3 or 4 channels (RGB, RGBA): luma `0.299 R + 0.587 G + 0.114 B` as one
    /// matrix product (the alpha channel is ignored). Any other count is an error (E0903).
    image to_grayscale(const image& img);

    /// A 1-channel image repeated into 3 channels (R = G = B).
    image gray_to_rgb(const image& img);

    /// RGB (3 channels) to HSV: hue [0, 360), saturation and value [0, 1]. Gray pixels get hue 0.
    image rgb_to_hsv(const image& img);

    /// HSV (hue in degrees, any value is wrapped; saturation and value in [0, 1]) back to RGB on 0..255.
    image hsv_to_rgb(const image& img);

    // ---- in place ------------------------------------------------------------------------------
    // The result is written into the pixels of `img` (same size, same channels), so every copy of
    // that handle sees it; `img` is returned for chaining. Pointwise operations need no extra
    // memory, the others compute into one temporary first.
    image& rgb_to_hsv_inplace(image& img);
    image& hsv_to_rgb_inplace(image& img);
}
