#pragma once

#include <cstddef>
#include <vector>
#include <cognitive_learn/module.hpp>
#include <cognitive_learn/functional/pool_plan.hpp>
#include <cognitive/properties/numeric_traits.hpp>

/**
 * @file pool_native.hpp
 * @brief Built-in pooling kernels, forward and backward.
 */

namespace cognitive::detail {
        /**
         * Calls `f(output_offset, input_offsets, cells)` once per output element: the real cells of the window,
         * and how many cells an average with `count_include_pad` divides by (real and explicit padding).
         */
        template<class F>
        void for_each_window(const pool_plan& p, F&& f) {
            const std::size_t in_size = p.in[0] * p.in[1] * p.in[2];
            const std::size_t out_size = p.out[0] * p.out[1] * p.out[2];
            std::vector<std::size_t> window;
            for (std::size_t nc = 0; nc < p.batch * p.channels; ++nc) {
                std::size_t o = nc * out_size;
                for (std::size_t a = 0; a < p.out[0]; ++a)
                for (std::size_t b = 0; b < p.out[1]; ++b)
                for (std::size_t c = 0; c < p.out[2]; ++c, ++o) {
                    const std::size_t at[3] = {a, b, c};
                    std::size_t first[3], begin[3], end[3], cells = 1;
                    for (int d = 0; d < 3; ++d) {
                        const std::size_t start = at[d] * p.stride[d];      // in padded coordinates
                        const std::size_t step = p.dil[d];
                        // Kernel positions j with pad <= start + j * step < pad + in.
                        begin[d] = start >= p.pad[d] ? 0 : (p.pad[d] - start + step - 1) / step;
                        const std::size_t limit = p.pad[d] + p.in[d];
                        const std::size_t below = start < limit ? (limit - start + step - 1) / step : 0;
                        end[d] = below < p.kernel[d] ? below : p.kernel[d];
                        first[d] = start;
                        const std::size_t padded_end = p.in[d] + 2 * p.pad[d];
                        cells *= start + p.kernel[d] <= padded_end ? p.kernel[d] : padded_end - start;
                    }
                    window.clear();
                    const auto pos = [&](int d, std::size_t j) { return first[d] + j * p.dil[d] - p.pad[d]; };
                    for (std::size_t i = begin[0]; i < end[0]; ++i)
                    for (std::size_t j = begin[1]; j < end[1]; ++j)
                    for (std::size_t k = begin[2]; k < end[2]; ++k) {
                        window.push_back(nc * in_size + (pos(0, i) * p.in[1] + pos(1, j)) * p.in[2] + pos(2, k));
                    }
                    f(o, window, cells);
                }
            }
        }

        template<class T>
        std::size_t arg_max_of(const T* x, const std::vector<std::size_t>& window) {
            std::size_t best = window[0];
            for (std::size_t i : window) {
                if (properties::is_nan(x[best])) break;
                if (properties::is_nan(x[i]) || x[best] < x[i]) best = i;
            }
            return best;
        }

        template<class T>
        void pool_forward_native(const pool_plan& p, const T* x, T* y) {
            for_each_window(p, [&](std::size_t o, const std::vector<std::size_t>& w, std::size_t cells) {
                if (p.is_max) {
                    y[o] = x[arg_max_of(x, w)];
                } else {
                    T sum{};
                    for (std::size_t i : w) sum += x[i];
                    y[o] = sum / static_cast<T>(p.count_include_pad ? cells : w.size());
                }
            });
        }

        /// `gx` must be zero on entry.
        template<class T>
        void pool_backward_native(const pool_plan& p, const T* x, const T* gy, T* gx) {
            for_each_window(p, [&](std::size_t o, const std::vector<std::size_t>& w, std::size_t cells) {
                if (p.is_max) {
                    gx[arg_max_of(x, w)] += gy[o];
                } else {
                    const T share = gy[o] / static_cast<T>(p.count_include_pad ? cells : w.size());
                    for (std::size_t i : w) gx[i] += share;
                }
            });
        }
}
