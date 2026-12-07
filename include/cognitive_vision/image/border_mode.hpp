#pragma once

#include <cognitive_vision/module.hpp>

/**
 * @file image/border_mode.hpp
 * @brief What lies outside the image: `border_mode`. (The enum alone: it needs no `image`.)
 *
 *   constant    a fixed value (default 0):          000|abcdefgh|000
 *   replicate   the edge pixel repeats:             aaa|abcdefgh|hhh
 *   reflect     mirrored without repeating the edge (OpenCV "reflect 101"):
 *                                                   dcb|abcdefgh|gfe
 */

namespace cognitive::vision {
    enum class border_mode { constant, replicate, reflect };
}
