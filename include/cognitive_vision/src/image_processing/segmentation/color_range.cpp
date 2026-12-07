#include <cstddef>

#include <cognitive/log/report.hpp>
#include <cognitive/ops/compare.hpp>
#include <cognitive/ops/logical.hpp>
#include "detail/pixels.hpp"
#include <cognitive_vision/image_processing/color/color_space.hpp>
#include <cognitive_vision/image_processing/segmentation/color_range.hpp>

namespace cognitive::vision::segmentation {
    namespace {
        /// 1-channel 0/255 image from a (h, w, 1) boolean tensor.
        image mask_from(const tensor<bool>& selected, std::size_t h, std::size_t w) {
            image out(h, w, 1);
            const auto in_access = selected.request_read();
            auto out_access = detail::write_pixels(out);
            const bool* src = in_access.data() + selected.offset();
            float* dst = out_access.data();
            for (std::size_t i = 0; i < h * w; ++i) dst[i] = src[i] ? 255.0f : 0.0f;
            return out;
        }
    }

    image in_range(const image& img, const std::vector<float>& lower, const std::vector<float>& upper) {
        if (lower.size() != img.channels() || upper.size() != img.channels()) {
            log::raise<log::code::range_channels>("in_range()", lower.size(), upper.size(), img.channels());
        }
        for (std::size_t k = 0; k < lower.size(); ++k) {
            if (lower[k] > upper[k]) log::raise<log::code::threshold_range>("in_range()", lower[k], upper[k]);
        }
        const auto lo = tensor<float>::from_flat({lower.size()}, std::span<const float>(lower));
        const auto hi = tensor<float>::from_flat({upper.size()}, std::span<const float>(upper));
        // Every channel inside its bounds: comparisons broadcast over (h, w, channels), all() folds the channels.
        const tensor<bool> inside = ((img.data() >= lo) && (img.data() <= hi)).all(2, true);
        return mask_from(inside, img.height(), img.width());
    }

    image segment_hsv(const image& rgb, const hsv_range& range) {
        const image hsv = color::rgb_to_hsv(rgb);
        image out(rgb.height(), rgb.width(), 1);
        const auto in_access = detail::read_pixels(hsv);
        auto out_access = detail::write_pixels(out);
        const float* src = in_access.data();
        float* dst = out_access.data();
        const bool wraps = range.hue_min > range.hue_max;
        for (std::size_t i = 0; i < rgb.height() * rgb.width(); ++i) {
            const float hue = src[3 * i], s = src[3 * i + 1], v = src[3 * i + 2];
            const bool hue_ok = wraps ? (hue >= range.hue_min || hue <= range.hue_max)
                                      : (hue >= range.hue_min && hue <= range.hue_max);
            const bool ok = hue_ok && s >= range.saturation_min && s <= range.saturation_max &&
                            v >= range.value_min && v <= range.value_max;
            dst[i] = ok ? 255.0f : 0.0f;
        }
        return out;
    }
}
