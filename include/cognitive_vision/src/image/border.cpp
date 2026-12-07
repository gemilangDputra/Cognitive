#include "detail/border_index.hpp"
#include "detail/pixels.hpp"
#include <cognitive_vision/image/border.hpp>

namespace cognitive::vision {
    image pad(const image& img, std::size_t top, std::size_t bottom, std::size_t left, std::size_t right,
              border_mode mode, float value) {
        const std::size_t h = img.height(), w = img.width(), c = img.channels();
        image out(h + top + bottom, w + left + right, c);
        const std::size_t oh = out.height(), ow = out.width();

        const auto in_access = detail::read_pixels(img);
        auto out_access = detail::write_pixels(out);
        const float* src = in_access.data();
        float* dst = out_access.data();

        for (std::size_t y = 0; y < oh; ++y) {
            const std::ptrdiff_t sy = detail::border_index(static_cast<std::ptrdiff_t>(y) - detail::as_signed(top),
                                                           detail::as_signed(h), mode);
            for (std::size_t x = 0; x < ow; ++x) {
                const std::ptrdiff_t sx = detail::border_index(
                    static_cast<std::ptrdiff_t>(x) - detail::as_signed(left), detail::as_signed(w), mode);
                float* d = dst + (y * ow + x) * c;
                if (sy < 0 || sx < 0) {
                    for (std::size_t k = 0; k < c; ++k) d[k] = value;
                } else {
                    const float* s = src + (static_cast<std::size_t>(sy) * w + static_cast<std::size_t>(sx)) * c;
                    for (std::size_t k = 0; k < c; ++k) d[k] = s[k];
                }
            }
        }
        return out;
    }

    image pad(const image& img, std::size_t amount, border_mode mode, float value) {
        return pad(img, amount, amount, amount, amount, mode, value);
    }
}
