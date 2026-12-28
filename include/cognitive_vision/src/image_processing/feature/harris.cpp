#include <algorithm>
#include <cmath>
#include <tuple>

#include <cognitive/log/report.hpp>
#include <cognitive/ops/unary_math.hpp>
#include "detail/checks.hpp"
#include "detail/pixels.hpp"
#include <cognitive_vision/image_processing/color/color_space.hpp>
#include <cognitive_vision/image_processing/edge/derivative.hpp>
#include <cognitive_vision/image_processing/feature/harris.hpp>
#include <cognitive_vision/image_processing/filter/blur.hpp>
#include "image_processing/feature/corner_pick.hpp"

namespace cognitive::vision::detail {
    using feature::corner;
    using feature::corner_params;

        std::vector<corner> pick_corners(const image& response, const corner_params& p, const char* where) {
            if (!(p.quality_level > 0.0 && p.quality_level <= 1.0)) {
                log::raise<log::code::sigma_invalid>(where, "quality_level (and at most 1)", p.quality_level);
            }
            const std::size_t h = response.height(), w = response.width();
            const auto access = read_pixels(response);
            const float* r = access.data();

            float best = 0.0f;
            for (std::size_t i = 0; i < h * w; ++i) best = std::max(best, r[i]);
            if (!(best > 0.0f)) return {};
            const float floor_value = static_cast<float>(p.quality_level) * best;

            // Local maxima of the 3x3 neighbourhood; of equal neighbours the first in reading order wins.
            std::vector<corner> found;
            for (std::size_t y = 0; y < h; ++y) {
                for (std::size_t x = 0; x < w; ++x) {
                    const float v = r[y * w + x];
                    if (v < floor_value || !(v > 0.0f)) continue;
                    bool peak = true;
                    for (int dy = -1; dy <= 1 && peak; ++dy) {
                        for (int dx = -1; dx <= 1; ++dx) {
                            if (dx == 0 && dy == 0) continue;
                            const std::ptrdiff_t ny = static_cast<std::ptrdiff_t>(y) + dy, nx = static_cast<std::ptrdiff_t>(x) + dx;
                            if (ny < 0 || nx < 0 || ny >= static_cast<std::ptrdiff_t>(h) || nx >= static_cast<std::ptrdiff_t>(w)) continue;
                            const float n = r[static_cast<std::size_t>(ny) * w + static_cast<std::size_t>(nx)];
                            const bool earlier = ny < static_cast<std::ptrdiff_t>(y) || (ny == static_cast<std::ptrdiff_t>(y) && nx < static_cast<std::ptrdiff_t>(x));
                            if (n > v || (n == v && earlier)) { peak = false; break; }
                        }
                    }
                    if (peak) found.push_back({x, y, v});
                }
            }
            std::sort(found.begin(), found.end(), [](const corner& a, const corner& b) {
                return std::tie(b.response, a.y, a.x) < std::tie(a.response, b.y, b.x);   // strongest first
            });

            std::vector<corner> chosen;
            const double min_sq = static_cast<double>(p.min_distance) * static_cast<double>(p.min_distance);
            for (const corner& c : found) {
                bool far_enough = true;
                for (const corner& k : chosen) {
                    const double dx = static_cast<double>(c.x) - static_cast<double>(k.x);
                    const double dy = static_cast<double>(c.y) - static_cast<double>(k.y);
                    if (dx * dx + dy * dy < min_sq) { far_enough = false; break; }
                }
                if (!far_enough) continue;
                chosen.push_back(c);
                if (p.max_corners != 0 && chosen.size() >= p.max_corners) break;
            }
            return chosen;
        }
}

namespace cognitive::vision::feature {
    namespace {
        struct structure {
            tensor<float> a, b, c;   // averaged gx*gx, gy*gy, gx*gy
        };

        /// The structure tensor of the picture. The gradients are scaled so that a full black / white edge
        /// is about 1: the absolute size of the responses then does not depend on the 0..255 scale.
        structure structure_tensor(const image& img, std::size_t block_size, border_mode border, const char* where) {
            detail::require_odd(block_size, where);
            const image gray = color::to_grayscale(img);
            constexpr float unit = 1.0f / 1020.0f;   // the Sobel derivative of a black / white step
            const tensor<float> gx = edge::sobel_x(gray, border).data() * unit;
            const tensor<float> gy = edge::sobel_y(gray, border).data() * unit;
            const auto average = [&](const tensor<float>& product) {
                const tensor<float> mean = filter::box_blur(image::from_tensor(product), block_size, border).data();
                return mean;
            };
            return {average(gx * gx), average(gy * gy), average(gx * gy)};
        }
    }

    image harris_response(const image& img, std::size_t block_size, double k, border_mode border) {
        if (!(k >= 0.0)) log::raise<log::code::sigma_invalid>("harris_response()", "k (at least 0)", k);
        const structure s = structure_tensor(img, block_size, border, "harris_response()");
        const tensor<float> trace = s.a + s.b;
        return image::from_tensor(s.a * s.b - s.c * s.c - trace * trace * static_cast<float>(k));
    }

    image shi_tomasi_response(const image& img, std::size_t block_size, border_mode border) {
        const structure s = structure_tensor(img, block_size, border, "shi_tomasi_response()");
        const tensor<float> half_gap = (s.a - s.b) * 0.5f;
        const tensor<float> root = (half_gap * half_gap + s.c * s.c).sqrt();
        return image::from_tensor((s.a + s.b) * 0.5f - root);
    }

    std::vector<corner> harris_corners(const image& img, const corner_params& params) {
        return detail::pick_corners(harris_response(img, params.block_size, params.k, params.border), params, "harris_corners()");
    }

    std::vector<corner> shi_tomasi_corners(const image& img, const corner_params& params) {
        return detail::pick_corners(shi_tomasi_response(img, params.block_size, params.border), params, "shi_tomasi_corners()");
    }
}
