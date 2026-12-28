#include <algorithm>
#include <array>
#include <cmath>

#include "detail/checks.hpp"
#include "detail/pixels.hpp"
#include <cognitive_vision/image_processing/segmentation/threshold.hpp>
#include "image_processing/segmentation/otsu.hpp"

namespace cognitive::vision::segmentation {
    namespace {
        /// `dst[i] = rule(src[i])`; `src` and `dst` may be the same memory.
        void apply_threshold(const float* src, float* dst, std::size_t count, double thresh, double max_value,
                             threshold_type type) {
            const float t = static_cast<float>(thresh), mv = static_cast<float>(max_value);
            for (std::size_t i = 0; i < count; ++i) {
                const float x = src[i];
                const bool above = x > t;
                switch (type) {
                    case threshold_type::binary:      dst[i] = above ? mv : 0.0f; break;
                    case threshold_type::binary_inv:  dst[i] = above ? 0.0f : mv; break;
                    case threshold_type::trunc:       dst[i] = above ? t : x; break;
                    case threshold_type::to_zero:     dst[i] = above ? x : 0.0f; break;
                    case threshold_type::to_zero_inv: dst[i] = above ? 0.0f : x; break;
                }
            }
        }
    }

    image threshold(const image& img, double thresh, double max_value, threshold_type type) {
        image out(img.height(), img.width(), img.channels());
        const auto in_access = detail::read_pixels(img);
        auto out_access = detail::write_pixels(out);
        apply_threshold(in_access.data(), out_access.data(), img.size(), thresh, max_value, type);
        return out;
    }

    image& threshold_inplace(image& img, double thresh, double max_value, threshold_type type) {
        auto access = detail::write_pixels(img);
        apply_threshold(access.data(), access.data(), img.size(), thresh, max_value, type);
        return img;
    }

    double otsu_threshold(const image& gray) {
        detail::require_channels(gray, "otsu_threshold()", 1);
        std::array<double, 256> histogram{};
        {
            const auto access = detail::read_pixels(gray);
            const float* src = access.data();
            for (std::size_t i = 0; i < gray.size(); ++i) {
                const float v = std::isnan(src[i]) ? 0.0f : std::clamp(src[i], 0.0f, 255.0f);
                histogram[static_cast<std::size_t>(std::lrint(v))] += 1.0;
            }
        }
        return detail::otsu_from_histogram(histogram, gray.size());
    }
}

namespace cognitive::vision::detail {
    double otsu_from_histogram(const std::array<double, 256>& histogram, std::size_t samples) {
        const double total = static_cast<double>(samples);
        double sum_all = 0.0;
        for (std::size_t i = 0; i < 256; ++i) sum_all += static_cast<double>(i) * histogram[i];

        double weight_background = 0.0, sum_background = 0.0, best_variance = -1.0;
        std::size_t best = 0;
        for (std::size_t t = 0; t < 256; ++t) {
            weight_background += histogram[t];
            if (weight_background == 0.0) continue;
            const double weight_foreground = total - weight_background;
            if (weight_foreground == 0.0) break;
            sum_background += static_cast<double>(t) * histogram[t];
            const double mean_background = sum_background / weight_background;
            const double mean_foreground = (sum_all - sum_background) / weight_foreground;
            const double between = weight_background * weight_foreground * (mean_background - mean_foreground) *
                                   (mean_background - mean_foreground);
            if (between > best_variance) {
                best_variance = between;
                best = t;
            }
        }
        return static_cast<double>(best);
    }
}
