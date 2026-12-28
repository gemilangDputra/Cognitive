#include <cmath>
#include <cstdint>
#include <vector>

#include <cognitive/log/report.hpp>
#include <cognitive/ops/unary_math.hpp>
#include "detail/pixels.hpp"
#include <cognitive_vision/image_processing/color/color_space.hpp>
#include <cognitive_vision/image_processing/edge/canny.hpp>
#include <cognitive_vision/image_processing/edge/derivative.hpp>
#include "image_processing/edge/hysteresis.hpp"

namespace cognitive::vision::detail {
    void canny_hysteresis(std::vector<std::uint8_t>& state, std::size_t h, std::size_t w) {
        // Hysteresis: weak candidates connected (8 neighbours) to a strong edge become edges.
        std::vector<std::size_t> stack;
        for (std::size_t i = 0; i < state.size(); ++i) {
            if (state[i] == 2) stack.push_back(i);
        }
        while (!stack.empty()) {
            const std::size_t i = stack.back();
            stack.pop_back();
            const std::size_t y = i / w, x = i % w;
            for (std::ptrdiff_t oy = -1; oy <= 1; ++oy) {
                for (std::ptrdiff_t ox = -1; ox <= 1; ++ox) {
                    const std::ptrdiff_t ny = static_cast<std::ptrdiff_t>(y) + oy, nx = static_cast<std::ptrdiff_t>(x) + ox;
                    if (ny < 0 || nx < 0 || ny >= static_cast<std::ptrdiff_t>(h) || nx >= static_cast<std::ptrdiff_t>(w)) continue;
                    const std::size_t j = static_cast<std::size_t>(ny) * w + static_cast<std::size_t>(nx);
                    if (state[j] == 1) {
                        state[j] = 2;
                        stack.push_back(j);
                    }
                }
            }
        }
    }
}

namespace cognitive::vision::edge {
    image canny(const image& img, double low_threshold, double high_threshold, bool l2_gradient) {
        if (!(low_threshold >= 0.0) || !(high_threshold >= low_threshold)) {
            log::raise<log::code::canny_thresholds>("canny()", low_threshold, high_threshold);
        }
        const image gray = color::to_grayscale(img);
        const std::size_t h = gray.height(), w = gray.width();

        const image gx = sobel_x(gray, border_mode::replicate);
        const image gy = sobel_y(gray, border_mode::replicate);
        const image magnitude = l2_gradient
            ? image::from_tensor((gx.data() * gx.data() + gy.data() * gy.data()).sqrt())
            : image::from_tensor(gx.data().abs() + gy.data().abs());

        image out(h, w, 1);
        const auto gx_access = detail::read_pixels(gx);
        const auto gy_access = detail::read_pixels(gy);
        const auto mag_access = detail::read_pixels(magnitude);
        auto out_access = detail::write_pixels(out);
        const float* dx = gx_access.data();
        const float* dy = gy_access.data();
        const float* mag = mag_access.data();
        float* dst = out_access.data();

        const float low = static_cast<float>(low_threshold), high = static_cast<float>(high_threshold);
        constexpr float tan22_5 = 0.41421356f, tan67_5 = 2.41421356f;

        // 0 = no edge, 1 = weak candidate, 2 = strong edge. Thinning: keep a pixel only if it is a local
        // maximum of the magnitude across the gradient direction (the border row/column never is).
        std::vector<std::uint8_t> state(h * w, 0);
        for (std::size_t y = 1; y + 1 < h; ++y) {
            for (std::size_t x = 1; x + 1 < w; ++x) {
                const std::size_t i = y * w + x;
                const float m = mag[i];
                if (m <= low) continue;
                const float ax = std::fabs(dx[i]), ay = std::fabs(dy[i]);
                bool peak;
                if (ay < ax * tan22_5) {            // gradient points left/right
                    peak = m > mag[i - 1] && m >= mag[i + 1];
                } else if (ay > ax * tan67_5) {     // gradient points up/down
                    peak = m > mag[i - w] && m >= mag[i + w];
                } else {                            // diagonal: which one depends on the signs
                    const std::ptrdiff_t s = (dx[i] < 0.0f) != (dy[i] < 0.0f) ? -1 : 1;
                    const std::size_t up_left = s == 1 ? i - w - 1 : i - w + 1;
                    const std::size_t down_right = s == 1 ? i + w + 1 : i + w - 1;
                    peak = m > mag[up_left] && m >= mag[down_right];
                }
                if (peak) state[i] = m > high ? 2 : 1;
            }
        }

        detail::canny_hysteresis(state, h, w);
        for (std::size_t i = 0; i < state.size(); ++i) dst[i] = state[i] == 2 ? 255.0f : 0.0f;
        return out;
    }
}
