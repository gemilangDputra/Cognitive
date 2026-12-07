#pragma once

#include <vector>

#include <cognitive_vision/module.hpp>

/**
 * @file image/layout.hpp
 * @brief How the pixels of an image are arranged in a tensor: `image_layout`, `tensor_options`.
 *
 * (Small on purpose: no `image` here, so `image.hpp` can use it.)
 *
 *   hwc   (height, width, channels): the layout of an `image`, of stb_image, OpenCV, PIL. The default.
 *   chw   (channels, height, width): the layout most neural-network code expects.
 *
 * `tensor_options` is what `to_tensor` / `from_tensor` (image/convert.hpp) apply on the way: the
 * layout, a scale and a per-channel mean / std. The order is the one of `torchvision.transforms`:
 *
 *     tensor = (pixel * scale - mean) / std          from_tensor undoes it: pixel = (tensor * std + mean) / scale
 */

namespace cognitive::vision {
    enum class image_layout { hwc, chw };

    struct tensor_options {
        image_layout layout = image_layout::hwc;
        double scale = 1.0;            ///< multiplied into every sample first (1.0 / 255 gives 0..1); must not be 0
        std::vector<float> mean;       ///< subtracted per channel after scaling (empty = none, else one per channel)
        std::vector<float> std;        ///< divided per channel after that (empty = none, else one per channel, all > 0)
    };
}
