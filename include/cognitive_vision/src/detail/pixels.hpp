#pragma once

// Private helpers of the cognitive_vision sources (not installed, not part of the public API).

#include <algorithm>
#include <cstddef>
#include <functional>
#include <optional>

#include <cognitive/log/report.hpp>
#include <cognitive/device/cpu/storage.hpp>
#include <cognitive_vision/image/image.hpp>

namespace cognitive::vision::detail {
    /// Shared read access to the (dense, row-major) pixels of an image.
    inline device::cpu::read_access<float> read_pixels(const image& img) { return img.data().request_read(); }

    /// Exclusive write access to the pixels of an image.
    inline device::cpu::write_access<float> write_pixels(image& img) { return img.data().request_write(); }

    /// Writes the pixels of `src` into the pixels of `dst` (same height, width and channels: E0930) and
    /// returns `dst`. The in-place forms of the operations end here.
    inline image& store(image& dst, const image& src) {
        if (dst.height() != src.height() || dst.width() != src.width() || dst.channels() != src.channels()) {
            log::raise<log::code::image_inplace_shape>("store()", dst.height(), dst.width(), dst.channels(),
                                                       src.height(), src.width(), src.channels());
        }
        if (dst.data().shares_storage_with(src.data())) return dst;   // already the same pixels
        // Lock in storage-address order (like tensor/paired_read.hpp), so that
        // store(a, b) and store(b, a) on two threads cannot deadlock.
        std::optional<device::cpu::read_access<float>> in;
        std::optional<device::cpu::write_access<float>> out;
        if (std::less<const void*>{}(src.data().storage_id(), dst.data().storage_id())) {
            in.emplace(src.data().request_read());
            out.emplace(dst.data().request_write());
        } else {
            out.emplace(dst.data().request_write());
            in.emplace(src.data().request_read());
        }
        std::copy_n(in->data(), src.size(), out->data());
        return dst;
    }

    inline std::ptrdiff_t as_signed(std::size_t v) noexcept { return static_cast<std::ptrdiff_t>(v); }
}
