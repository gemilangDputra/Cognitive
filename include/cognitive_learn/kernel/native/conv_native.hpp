#pragma once

#include <cognitive_learn/module.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include <cognitive/kernel/native/parallel.hpp>
#include <cognitive_learn/functional/conv_plan.hpp>

/**
 * @file conv_native.hpp
 * @brief The built-in convolution kernels (any element type with `+` and `*`).
 *
 * All operands are packed row-major arrays:
 *     x {N, C_in, D, H, W}    w {C_out, C_in / groups, KD, KH, KW}    y {N, C_out, OD, OH, OW}
 * (the spatial dimensions of 1-d and 2-d calls are padded with ones, see conv_plan.hpp).
 *
 * Three kernels: `forward`, `backward_data` (the gradient of the input) and `backward_weight` (the gradient
 * of the weight and the bias). Each splits its work so that no two threads write the same element. The inner
 * loop runs along the width with its bounds clamped once per tap, so it has no branches.
 */

namespace cognitive::detail {
    /// `[lo, hi)`: the output positions `o` in `[0, count)` for which `o * stride - pad + tap` lies in `[0, extent)`.
    inline void valid_range(std::size_t count, std::size_t extent, std::size_t stride, std::size_t pad,
                            std::size_t tap, std::size_t& lo, std::size_t& hi) noexcept {
        const auto s = static_cast<std::ptrdiff_t>(stride);
        const auto shift = static_cast<std::ptrdiff_t>(pad) - static_cast<std::ptrdiff_t>(tap);   // need o*s >= shift
        const auto last = static_cast<std::ptrdiff_t>(extent) - 1 + shift;                         // and o*s <= last
        if (last < 0) { lo = hi = 0; return; }
        const std::ptrdiff_t first = shift <= 0 ? 0 : (shift + s - 1) / s;
        const std::ptrdiff_t stop = last / s + 1;
        lo = static_cast<std::size_t>(first);
        hi = static_cast<std::size_t>(std::min<std::ptrdiff_t>(stop, static_cast<std::ptrdiff_t>(count)));
        if (hi < lo) hi = lo;
    }

    /// Items per thread so that small convolutions stay on the calling thread.
    inline std::size_t conv_grain(std::size_t items, std::size_t work) noexcept {
        if (items == 0) return 1;
        const std::size_t per_item = std::max<std::size_t>(work / items, 1);
        return std::max<std::size_t>((std::size_t{1} << 15) / per_item, 1);
    }

    /// `y = conv(x, w) + b`; `b` may be null.
    template<class T>
    void conv_forward_native(const conv_plan& p, const T* x, const T* w, const T* b, T* y) {
        const std::size_t ov = p.out_volume(), kv = p.kernel_volume(), iv = p.in_volume();
        const std::size_t items = p.batch * p.cout;
        detail::parallel_for(items, conv_grain(items, p.work()), [&](std::size_t begin, std::size_t end) {
            for (std::size_t item = begin; item < end; ++item) {
                const std::size_t n = item / p.cout, co = item % p.cout, g = co / p.cout_g;
                T* out = y + item * ov;
                const T init = b ? b[co] : T{};
                for (std::size_t i = 0; i < ov; ++i) out[i] = init;

                for (std::size_t cg = 0; cg < p.cin_g; ++cg) {
                    const T* in = x + (n * p.cin + g * p.cin_g + cg) * iv;
                    const T* wk = w + (co * p.cin_g + cg) * kv;
                    for (std::size_t kd = 0; kd < p.kernel[0]; ++kd)
                    for (std::size_t kh = 0; kh < p.kernel[1]; ++kh)
                    for (std::size_t kw = 0; kw < p.kernel[2]; ++kw) {
                        const T wv = wk[(kd * p.kernel[1] + kh) * p.kernel[2] + kw];
                        std::size_t dlo, dhi, hlo, hhi, wlo, whi;
                        valid_range(p.out[0], p.in[0], p.stride[0], p.pad[0], kd * p.dil[0], dlo, dhi);
                        valid_range(p.out[1], p.in[1], p.stride[1], p.pad[1], kh * p.dil[1], hlo, hhi);
                        valid_range(p.out[2], p.in[2], p.stride[2], p.pad[2], kw * p.dil[2], wlo, whi);
                        for (std::size_t od = dlo; od < dhi; ++od) {
                            const std::size_t id = od * p.stride[0] + kd * p.dil[0] - p.pad[0];
                            for (std::size_t oh = hlo; oh < hhi; ++oh) {
                                const std::size_t ih = oh * p.stride[1] + kh * p.dil[1] - p.pad[1];
                                const T* src = in + (id * p.in[1] + ih) * p.in[2];
                                T* dst = out + (od * p.out[1] + oh) * p.out[2];
                                for (std::size_t ow = wlo; ow < whi; ++ow) {
                                    dst[ow] = dst[ow] + wv * src[ow * p.stride[2] + kw * p.dil[2] - p.pad[2]];
                                }
                            }
                        }
                    }
                }
            }
        });
    }

    /// `gx = d loss / d x` from the output gradient `gy` (`gx` is overwritten).
    template<class T>
    void conv_backward_data_native(const conv_plan& p, const T* w, const T* gy, T* gx) {
        const std::size_t ov = p.out_volume(), kv = p.kernel_volume(), iv = p.in_volume();
        const std::size_t items = p.batch * p.cin;
        detail::parallel_for(items, conv_grain(items, p.work()), [&](std::size_t begin, std::size_t end) {
            for (std::size_t item = begin; item < end; ++item) {
                const std::size_t n = item / p.cin, ci = item % p.cin, g = ci / p.cin_g, cg = ci % p.cin_g;
                T* dx = gx + item * iv;
                for (std::size_t i = 0; i < iv; ++i) dx[i] = T{};

                for (std::size_t co = g * p.cout_g; co < (g + 1) * p.cout_g; ++co) {
                    const T* dy = gy + (n * p.cout + co) * ov;
                    const T* wk = w + (co * p.cin_g + cg) * kv;
                    for (std::size_t kd = 0; kd < p.kernel[0]; ++kd)
                    for (std::size_t kh = 0; kh < p.kernel[1]; ++kh)
                    for (std::size_t kw = 0; kw < p.kernel[2]; ++kw) {
                        const T wv = wk[(kd * p.kernel[1] + kh) * p.kernel[2] + kw];
                        std::size_t dlo, dhi, hlo, hhi, wlo, whi;
                        valid_range(p.out[0], p.in[0], p.stride[0], p.pad[0], kd * p.dil[0], dlo, dhi);
                        valid_range(p.out[1], p.in[1], p.stride[1], p.pad[1], kh * p.dil[1], hlo, hhi);
                        valid_range(p.out[2], p.in[2], p.stride[2], p.pad[2], kw * p.dil[2], wlo, whi);
                        for (std::size_t od = dlo; od < dhi; ++od) {
                            const std::size_t id = od * p.stride[0] + kd * p.dil[0] - p.pad[0];
                            for (std::size_t oh = hlo; oh < hhi; ++oh) {
                                const std::size_t ih = oh * p.stride[1] + kh * p.dil[1] - p.pad[1];
                                T* dst = dx + (id * p.in[1] + ih) * p.in[2];
                                const T* src = dy + (od * p.out[1] + oh) * p.out[2];
                                for (std::size_t ow = wlo; ow < whi; ++ow) {
                                    T& d = dst[ow * p.stride[2] + kw * p.dil[2] - p.pad[2]];
                                    d = d + wv * src[ow];
                                }
                            }
                        }
                    }
                }
            }
        });
    }

    /// `gw` and `gb` (null: skipped) from the input and the output gradient; both are overwritten.
    template<class T>
    void conv_backward_weight_native(const conv_plan& p, const T* x, const T* gy, T* gw, T* gb) {
        const std::size_t ov = p.out_volume(), kv = p.kernel_volume(), iv = p.in_volume();
        detail::parallel_for(p.cout, conv_grain(p.cout, p.work()), [&](std::size_t begin, std::size_t end) {
            for (std::size_t co = begin; co < end; ++co) {
                const std::size_t g = co / p.cout_g;
                if (gb) {
                    T total{};
                    for (std::size_t n = 0; n < p.batch; ++n) {
                        const T* dy = gy + (n * p.cout + co) * ov;
                        for (std::size_t i = 0; i < ov; ++i) total = total + dy[i];
                    }
                    gb[co] = total;
                }
                for (std::size_t cg = 0; cg < p.cin_g; ++cg) {
                    T* dw = gw + (co * p.cin_g + cg) * kv;
                    for (std::size_t kd = 0; kd < p.kernel[0]; ++kd)
                    for (std::size_t kh = 0; kh < p.kernel[1]; ++kh)
                    for (std::size_t kw = 0; kw < p.kernel[2]; ++kw) {
                        std::size_t dlo, dhi, hlo, hhi, wlo, whi;
                        valid_range(p.out[0], p.in[0], p.stride[0], p.pad[0], kd * p.dil[0], dlo, dhi);
                        valid_range(p.out[1], p.in[1], p.stride[1], p.pad[1], kh * p.dil[1], hlo, hhi);
                        valid_range(p.out[2], p.in[2], p.stride[2], p.pad[2], kw * p.dil[2], wlo, whi);
                        T total{};
                        for (std::size_t n = 0; n < p.batch; ++n) {
                            const T* in = x + (n * p.cin + g * p.cin_g + cg) * iv;
                            const T* dy = gy + (n * p.cout + co) * ov;
                            for (std::size_t od = dlo; od < dhi; ++od) {
                                const std::size_t id = od * p.stride[0] + kd * p.dil[0] - p.pad[0];
                                for (std::size_t oh = hlo; oh < hhi; ++oh) {
                                    const std::size_t ih = oh * p.stride[1] + kh * p.dil[1] - p.pad[1];
                                    const T* src = in + (id * p.in[1] + ih) * p.in[2];
                                    const T* grad = dy + (od * p.out[1] + oh) * p.out[2];
                                    for (std::size_t ow = wlo; ow < whi; ++ow) {
                                        total = total + grad[ow] * src[ow * p.stride[2] + kw * p.dil[2] - p.pad[2]];
                                    }
                                }
                            }
                        }
                        dw[(kd * p.kernel[1] + kh) * p.kernel[2] + kw] = total;
                    }
                }
            }
        });
    }
}
