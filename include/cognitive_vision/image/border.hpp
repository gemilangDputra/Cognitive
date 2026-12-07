#pragma once

#include <cstddef>

#include <cognitive_vision/image/border_mode.hpp>
#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/module.hpp>

/**
 * @file image/border.hpp
 * @brief Growing an image by a border: `pad` (`border_mode` itself is in border_mode.hpp).
 *
 * Filters and warps read pixels beyond the edge. The border mode says which:
 *
 *   constant    a fixed value (default 0):          000|abcdefgh|000
 *   replicate   the edge pixel repeats:             aaa|abcdefgh|hhh
 *   reflect     mirrored without repeating the edge (OpenCV "reflect 101"):
 *                                                   dcb|abcdefgh|gfe
 */

namespace cognitive::vision {
    /// A larger image with `top`, `bottom`, `left` and `right` extra rows / columns filled by `mode`.
    /// `value` is used by `border_mode::constant` (every channel).
    image pad(const image& img, std::size_t top, std::size_t bottom, std::size_t left, std::size_t right,
              border_mode mode = border_mode::constant, float value = 0.0f);

    /// The same amount on every side.
    image pad(const image& img, std::size_t amount, border_mode mode = border_mode::constant,
              float value = 0.0f);
}
