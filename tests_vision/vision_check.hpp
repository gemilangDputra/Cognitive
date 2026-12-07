#pragma once

#include <cmath>
#include <vector>

#include <cognitive/tensor/tensor.hpp>   // the tests compute with the pixels of images
#include <cognitive_vision/image/image.hpp>
#include <check.hpp>

// Helpers shared by the vision tests.

#define CHECK_NEAR(actual, expected, eps)                                              \
    do {                                                                               \
        const double a_ = static_cast<double>(actual);                                 \
        const double e_ = static_cast<double>(expected);                               \
        if (!(std::fabs(a_ - e_) <= (eps))) {                                          \
            ++test::failures();                                                        \
            std::cerr << __FILE__ << ":" << __LINE__ << ": CHECK_NEAR failed: " #actual \
                      << " = " << a_ << ", expected " << e_ << " (+-" << (eps) << ")\n"; \
        }                                                                              \
    } while (0)

namespace vt {
    using namespace cognitive;
    using namespace cognitive::vision;

    /// Image from rows of values (1 channel).
    inline image gray(const std::vector<std::vector<float>>& rows) {
        const std::size_t h = rows.size(), w = rows[0].size();
        image out(h, w, 1);
        for (std::size_t y = 0; y < h; ++y)
            for (std::size_t x = 0; x < w; ++x) out.data()(y, x, 0) = rows[y][x];
        return out;
    }

    /// Largest absolute difference between two images of the same shape.
    inline double max_diff(const image& a, const image& b) {
        if (a.height() != b.height() || a.width() != b.width() || a.channels() != b.channels()) return 1e30;
        double worst = 0.0;
        for (std::size_t y = 0; y < a.height(); ++y)
            for (std::size_t x = 0; x < a.width(); ++x)
                for (std::size_t c = 0; c < a.channels(); ++c)
                    worst = std::max(worst, static_cast<double>(std::fabs(a.at(y, x, c) - b.at(y, x, c))));
        return worst;
    }

    /// A deterministic, non-symmetric RGB test picture.
    inline image pattern(std::size_t h, std::size_t w) {
        image out(h, w, 3);
        for (std::size_t y = 0; y < h; ++y)
            for (std::size_t x = 0; x < w; ++x) {
                out.data()(y, x, 0) = static_cast<float>((37 * y + 11 * x) % 256);
                out.data()(y, x, 1) = static_cast<float>((17 * y + 53 * x + 7) % 256);
                out.data()(y, x, 2) = static_cast<float>((29 * y * x + 3) % 256);
            }
        return out;
    }

    inline std::size_t count_value(const image& img, float value) {
        std::size_t n = 0;
        for (std::size_t y = 0; y < img.height(); ++y)
            for (std::size_t x = 0; x < img.width(); ++x)
                if (img.at(y, x, 0) == value) ++n;
        return n;
    }
}
