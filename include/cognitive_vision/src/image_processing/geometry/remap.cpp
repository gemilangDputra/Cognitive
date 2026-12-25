#include <algorithm>
#include <cmath>

#include <cognitive/kernel/native/parallel.hpp>
#include <cognitive/log/report.hpp>
#include <cognitive/ops/arithmetic.hpp>
#include "detail/border_index.hpp"
#include "detail/pixels.hpp"
#include "image_processing/geometry/remap.hpp"

namespace cognitive::vision::detail {
    namespace {
        /// The pixels (along one axis) that contribute to a sample at fractional position `v`, with weights.
        struct taps {
            int n = 0;
            std::ptrdiff_t index[4] = {0, 0, 0, 0};   // -1: outside with a constant border
            float weight[4] = {0, 0, 0, 0};
        };

        void make_taps(double v, geometry::interpolation method, std::ptrdiff_t size, border_mode border, taps& t) {
            switch (method) {
                case geometry::interpolation::nearest:
                    t.n = 1;
                    t.index[0] = detail::border_index(static_cast<std::ptrdiff_t>(std::floor(v + 0.5)), size, border);
                    t.weight[0] = 1.0f;
                    break;
                case geometry::interpolation::bilinear: {
                    const double base = std::floor(v);
                    const float f = static_cast<float>(v - base);
                    const auto i0 = static_cast<std::ptrdiff_t>(base);
                    t.n = 2;
                    t.index[0] = detail::border_index(i0, size, border);
                    t.index[1] = detail::border_index(i0 + 1, size, border);
                    t.weight[0] = 1.0f - f;
                    t.weight[1] = f;
                    break;
                }
                case geometry::interpolation::bicubic: {
                    const double base = std::floor(v);
                    const float f = static_cast<float>(v - base);
                    const auto i0 = static_cast<std::ptrdiff_t>(base);
                    const float f2 = f * f, f3 = f2 * f;
                    t.n = 4;                                    // Catmull-Rom spline
                    t.weight[0] = -0.5f * f3 + f2 - 0.5f * f;
                    t.weight[1] = 1.5f * f3 - 2.5f * f2 + 1.0f;
                    t.weight[2] = -1.5f * f3 + 2.0f * f2 + 0.5f * f;
                    t.weight[3] = 0.5f * f3 - 0.5f * f2;
                    for (int k = 0; k < 4; ++k) t.index[k] = detail::border_index(i0 - 1 + k, size, border);
                    break;
                }
            }
        }

    }

    image remap(const image& src, const inverse_map& map, std::size_t out_h, std::size_t out_w,
                geometry::interpolation method, border_mode border, float border_value) {
        if (out_h == 0 || out_w == 0) log::raise<log::code::target_size>("warp", out_h, out_w);

        image out(out_h, out_w, src.channels());
        const std::size_t c = src.channels();
        const auto h = detail::as_signed(src.height()), w = detail::as_signed(src.width());

        const auto in_access = detail::read_pixels(src);
        auto out_access = detail::write_pixels(out);
        const float* in = in_access.data();
        float* dst = out_access.data();

        // The coordinates of a band of rows are computed with tensor arithmetic, a band at a time so
        // that huge pictures do not need huge coordinate tensors.
        const std::size_t band = std::max<std::size_t>(1, (std::size_t{1} << 18) / out_w);
        const tensor<double> xs = tensor<double>::arange(0.0, static_cast<double>(out_w)).reshape({1, static_cast<std::ptrdiff_t>(out_w)});
        const double* a = map.a;

        for (std::size_t y0 = 0; y0 < out_h; y0 += band) {
            const std::size_t y1 = std::min(out_h, y0 + band);
            const tensor<double> ys = tensor<double>::arange(static_cast<double>(y0), static_cast<double>(y1))
                                          .reshape({static_cast<std::ptrdiff_t>(y1 - y0), 1});
            tensor<double> sx = xs * a[0] + ys * a[1] + a[2];   // (rows, out_w) by broadcasting
            tensor<double> sy = xs * a[3] + ys * a[4] + a[5];
            if (map.perspective) {
                const tensor<double> d = xs * a[6] + ys * a[7] + a[8];
                sx = sx / d;
                sy = sy / d;
            }

            const auto sx_access = sx.request_read();
            const auto sy_access = sy.request_read();
            const double* px = sx_access.data() + sx.offset();
            const double* py = sy_access.data() + sy.offset();

            cognitive::detail::parallel_for(y1 - y0, 8, [&](std::size_t begin, std::size_t end) {
                for (std::size_t r = begin; r < end; ++r) {
                    for (std::size_t x = 0; x < out_w; ++x) {
                        const double vx = px[r * out_w + x], vy = py[r * out_w + x];
                        float* o = dst + ((y0 + r) * out_w + x) * c;
                        if (!std::isfinite(vx) || !std::isfinite(vy) || std::fabs(vx) > 1e9 || std::fabs(vy) > 1e9) {
                            for (std::size_t k = 0; k < c; ++k) o[k] = border_value;
                            continue;
                        }
                        taps tx, ty;
                        make_taps(vx, method, w, border, tx);
                        make_taps(vy, method, h, border, ty);
                        float acc[4] = {0, 0, 0, 0};
                        for (std::size_t k0 = 0; k0 < c; k0 += 4) {
                            const std::size_t span = std::min<std::size_t>(4, c - k0);
                            for (std::size_t k = 0; k < span; ++k) acc[k] = 0.0f;
                            for (int j = 0; j < ty.n; ++j) {
                                for (int i = 0; i < tx.n; ++i) {
                                    const float wgt = ty.weight[j] * tx.weight[i];
                                    if (ty.index[j] < 0 || tx.index[i] < 0) {
                                        for (std::size_t k = 0; k < span; ++k) acc[k] += wgt * border_value;
                                    } else {
                                        const float* s = in + (static_cast<std::size_t>(ty.index[j]) * static_cast<std::size_t>(w) +
                                                               static_cast<std::size_t>(tx.index[i])) * c + k0;
                                        for (std::size_t k = 0; k < span; ++k) acc[k] += wgt * s[k];
                                    }
                                }
                            }
                            for (std::size_t k = 0; k < span; ++k) o[k0 + k] = acc[k];
                        }
                    }
                }
            });
        }
        return out;
    }

}
