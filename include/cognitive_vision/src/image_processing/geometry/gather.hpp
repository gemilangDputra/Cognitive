#pragma once

// Private to the geometry sources: building an image by reading the source pixel of every output pixel.

#include <cstddef>
#include <utility>

#include "detail/pixels.hpp"
#include <cognitive_vision/image/image.hpp>

namespace cognitive::vision::detail {
    template<class Map>   // Map: (y, x) of the output -> (y, x) of the input
    image gather(const image& img, std::size_t out_h, std::size_t out_w, Map map) {
        image out(out_h, out_w, img.channels());
        const std::size_t c = img.channels(), w = img.width();
        const auto in_access = read_pixels(img);
        auto out_access = write_pixels(out);
        const float* in = in_access.data();
        float* dst = out_access.data();
        for (std::size_t y = 0; y < out_h; ++y) {
            for (std::size_t x = 0; x < out_w; ++x) {
                const auto [sy, sx] = map(y, x);
                const float* s = in + (sy * w + sx) * c;
                float* d = dst + (y * out_w + x) * c;
                for (std::size_t k = 0; k < c; ++k) d[k] = s[k];
            }
        }
        return out;
    }
}
