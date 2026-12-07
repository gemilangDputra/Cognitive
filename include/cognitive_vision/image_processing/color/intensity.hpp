#pragma once

#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/module.hpp>

/**
 * @file image_processing/color/intensity.hpp
 * @brief Per-sample intensity changes: invert, brightness / contrast, clamping.
 *
 * Every function maps each sample on its own, so the channel count does not matter and the
 * result has the size of the input. Samples are on the 0 to 255 scale.
 */

namespace cognitive::vision::color {
    /// `255 - x` for every sample.
    image invert(const image& img);

    /// `contrast * x + brightness` for every sample, clamped to [0, 255].
    image adjust_brightness_contrast(const image& img, float contrast = 1.0f, float brightness = 0.0f);

    /// Every sample limited to [low, high].
    image clamp_pixels(const image& img, float low = 0.0f, float high = 255.0f);

    // ---- in place ------------------------------------------------------------------------------
    // The result is written into the pixels of `img` (same size, same channels), so every copy of
    // that handle sees it; `img` is returned for chaining. Pointwise operations need no extra
    // memory, the others compute into one temporary first.
    image& invert_inplace(image& img);
    image& adjust_brightness_contrast_inplace(image& img, float contrast = 1.0f, float brightness = 0.0f);
    image& clamp_pixels_inplace(image& img, float low = 0.0f, float high = 255.0f);
}
