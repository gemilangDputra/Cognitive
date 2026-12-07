#include <algorithm>
#include <array>
#include <cmath>

#include <cognitive/log/report.hpp>
#include <cognitive/ops/matmul.hpp>
#include "detail/checks.hpp"
#include "detail/pixels.hpp"
#include <cognitive_vision/image_processing/color/color_space.hpp>

namespace cognitive::vision::color {
    image to_grayscale(const image& img) {
        if (img.channels() == 1) return img.clone();
        if (img.channels() != 3 && img.channels() != 4) {
            log::raise<log::code::image_channels>("to_grayscale()", img.channels(), "to_grayscale", "1, 3 or 4");
        }
        const std::ptrdiff_t h = detail::as_signed(img.height()), w = detail::as_signed(img.width());

        // (pixels, 3) @ (3, 1): the luma of every pixel in one matrix product.
        const tensor<float> rgb = img.channels() == 3 ? img.data() : img.data().slice(2, 0, 3).copy();
        const std::array<float, 3> luma_weights = {0.299f, 0.587f, 0.114f};
        const auto weights = tensor<float>::from_flat({3, 1}, std::span<const float>(luma_weights));
        const tensor<float> luma = rgb.reshape({h * w, 3}).matmul(weights);
        return image::from_tensor(luma.reshape({h, w, 1}));
    }

    image gray_to_rgb(const image& img) {
        detail::require_channels(img, "gray_to_rgb()", 1);
        return image::from_tensor(img.data().expand({img.height(), img.width(), 3}).copy());
    }

    image rgb_to_hsv(const image& img) {
        detail::require_channels(img, "rgb_to_hsv()", 3);
        image out(img.height(), img.width(), 3);
        const auto in_access = detail::read_pixels(img);
        auto out_access = detail::write_pixels(out);
        const float* src = in_access.data();
        float* dst = out_access.data();
        const std::size_t pixels = img.height() * img.width();
        for (std::size_t i = 0; i < pixels; ++i) {
            const float r = src[3 * i] / 255.0f, g = src[3 * i + 1] / 255.0f, b = src[3 * i + 2] / 255.0f;
            const float vmax = std::max({r, g, b}), vmin = std::min({r, g, b});
            const float delta = vmax - vmin;
            float hue = 0.0f;
            if (delta > 0.0f) {
                if (vmax == r)      hue = 60.0f * (g - b) / delta;
                else if (vmax == g) hue = 60.0f * (b - r) / delta + 120.0f;
                else                hue = 60.0f * (r - g) / delta + 240.0f;
                if (hue < 0.0f) hue += 360.0f;
                if (hue >= 360.0f) hue -= 360.0f;
            }
            dst[3 * i] = hue;
            dst[3 * i + 1] = vmax > 0.0f ? delta / vmax : 0.0f;
            dst[3 * i + 2] = vmax;
        }
        return out;
    }

    image hsv_to_rgb(const image& img) {
        detail::require_channels(img, "hsv_to_rgb()", 3);
        image out(img.height(), img.width(), 3);
        const auto in_access = detail::read_pixels(img);
        auto out_access = detail::write_pixels(out);
        const float* src = in_access.data();
        float* dst = out_access.data();
        const std::size_t pixels = img.height() * img.width();
        for (std::size_t i = 0; i < pixels; ++i) {
            float hue = std::fmod(src[3 * i], 360.0f);
            if (hue < 0.0f) hue += 360.0f;
            const float s = std::clamp(src[3 * i + 1], 0.0f, 1.0f), v = std::clamp(src[3 * i + 2], 0.0f, 1.0f);
            const float chroma = v * s;
            const float sector = hue / 60.0f;
            const float x = chroma * (1.0f - std::fabs(std::fmod(sector, 2.0f) - 1.0f));
            float r = 0, g = 0, b = 0;
            switch (static_cast<int>(sector)) {
                case 0: r = chroma; g = x; break;
                case 1: r = x; g = chroma; break;
                case 2: g = chroma; b = x; break;
                case 3: g = x; b = chroma; break;
                case 4: r = x; b = chroma; break;
                default: r = chroma; b = x; break;
            }
            const float m = v - chroma;
            dst[3 * i] = (r + m) * 255.0f;
            dst[3 * i + 1] = (g + m) * 255.0f;
            dst[3 * i + 2] = (b + m) * 255.0f;
        }
        return out;
    }
}
