#include <utility>

#include "image_processing/geometry/gather.hpp"
#include <cognitive_vision/image_processing/geometry/flip.hpp>

namespace cognitive::vision::geometry {
    image flip_horizontal(const image& img) {
        const std::size_t w = img.width();
        return detail::gather(img, img.height(), w, [&](std::size_t y, std::size_t x) { return std::pair{y, w - 1 - x}; });
    }

    image flip_vertical(const image& img) {
        const std::size_t h = img.height();
        return detail::gather(img, h, img.width(), [&](std::size_t y, std::size_t x) { return std::pair{h - 1 - y, x}; });
    }
}
