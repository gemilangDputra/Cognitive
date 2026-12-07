#pragma once

// Private argument checks of the cognitive_vision sources (not installed, not part of the public API).

#include <cstddef>
#include <string_view>

#include <cognitive/log/report.hpp>
#include <cognitive_vision/image/image.hpp>

namespace cognitive::vision::detail {
    inline void require_channels(const image& img, std::string_view where, std::size_t wanted) {
        if (img.channels() != wanted) {
            log::raise<log::code::image_channels>(where, img.channels(), where, wanted);
        }
    }

    inline void require_odd(std::size_t ksize, std::string_view where) {
        if (ksize == 0 || ksize % 2 == 0) log::raise<log::code::kernel_size>(where, ksize);
    }

    /// A kernel larger than the image is legal but the result is mostly border.
    inline void warn_large_kernel(const image& img, std::size_t ksize, std::string_view where) {
        if (ksize > img.height() || ksize > img.width()) {
            log::warn<log::code::kernel_exceeds_image>(where, ksize, img.height(), img.width());
        }
    }
}
