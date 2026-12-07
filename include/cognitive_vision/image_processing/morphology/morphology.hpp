#pragma once

#include <cstddef>

#include <cognitive_vision/image/image.hpp>
#include <cognitive_vision/module.hpp>

/**
 * @file image_processing/morphology/morphology.hpp
 * @brief Erosion and dilation with a square window, and opening / closing. Mostly used on masks.
 *
 * Erosion takes the minimum of a `ksize` x `ksize` window (bright areas shrink), dilation the maximum
 * (bright areas grow). Pixels beyond the edge repeat the edge pixel, so the border does not erode.
 * `ksize` must be odd.
 */

namespace cognitive::vision::morphology {
    image erode(const image& img, std::size_t ksize = 3, std::size_t iterations = 1);
    image dilate(const image& img, std::size_t ksize = 3, std::size_t iterations = 1);

    /// Erode then dilate: removes small bright specks.
    image morphology_open(const image& img, std::size_t ksize = 3, std::size_t iterations = 1);

    /// Dilate then erode: closes small dark holes.
    image morphology_close(const image& img, std::size_t ksize = 3, std::size_t iterations = 1);

    // ---- in place ------------------------------------------------------------------------------
    // The result is written into the pixels of `img` (same size, same channels), so every copy of
    // that handle sees it; `img` is returned for chaining. Pointwise operations need no extra
    // memory, the others compute into one temporary first.
    image& erode_inplace(image& img, std::size_t ksize = 3, std::size_t iterations = 1);
    image& dilate_inplace(image& img, std::size_t ksize = 3, std::size_t iterations = 1);
    image& morphology_open_inplace(image& img, std::size_t ksize = 3, std::size_t iterations = 1);
    image& morphology_close_inplace(image& img, std::size_t ksize = 3, std::size_t iterations = 1);
}
