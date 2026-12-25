#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <vector>
#include <cognitive/kernel/native/elementwise.hpp>
#include <cognitive/log/report.hpp>
#include <cognitive/tensor/core.hpp>
#include <cognitive_learn/functional/unfold_plan.hpp>

/**
 * @file unfold_native.hpp
 * @brief Index map and block copy behind `unfold` / `fold`.
 */

namespace cognitive::learn::functional::detail {
    /// For every element of the {C * K, L} columns of one sample: its index in {C, spatial...}, or -1 on padding.
    template<std::size_t D>
    std::vector<std::ptrdiff_t> block_map(std::size_t channels, const std::array<std::size_t, D>& size,
                                          const unfold_options<D>& o, std::size_t& kernel_cells,
                                          std::size_t& blocks, const char* where) {
        std::array<std::size_t, D> count{};
        kernel_cells = blocks = 1;
        std::size_t volume = 1;
        for (std::size_t d = 0; d < D; ++d) {
            const std::size_t k = o.kernel[d], s = o.stride[d], dil = o.dilation[d], pad = o.padding[d];
            if (k == 0 || s == 0 || dil == 0 || size[d] == 0 || size[d] + 2 * pad < dil * (k - 1) + 1) {
                log::raise<log::code::unfold_invalid>(where, "kernel " + std::to_string(k) + ", stride " +
                    std::to_string(s) + ", padding " + std::to_string(pad) + ", dilation " + std::to_string(dil) +
                    " do not fit length " + std::to_string(size[d]));
            }
            count[d] = (size[d] + 2 * pad - dil * (k - 1) - 1) / s + 1;
            kernel_cells *= k;
            blocks *= count[d];
            volume *= size[d];
        }
        std::vector<std::ptrdiff_t> map(channels * kernel_cells * blocks);
        for (std::size_t b = 0; b < blocks; ++b) {
            for (std::size_t k = 0; k < kernel_cells; ++k) {
                std::size_t rest_b = b, rest_k = k, stride_of = 1, flat = 0;
                bool inside = true;
                for (std::size_t d = D; d-- > 0;) {
                    const std::size_t at = (rest_b % count[d]) * o.stride[d] + (rest_k % o.kernel[d]) * o.dilation[d];
                    rest_b /= count[d];
                    rest_k /= o.kernel[d];
                    if (at < o.padding[d] || at - o.padding[d] >= size[d]) inside = false;
                    else flat += (at - o.padding[d]) * stride_of;
                    stride_of *= size[d];
                }
                for (std::size_t c = 0; c < channels; ++c) {
                    map[(c * kernel_cells + k) * blocks + b] =
                        inside ? static_cast<std::ptrdiff_t>(c * volume + flat) : -1;
                }
            }
        }
        return map;
    }

    /// `to` (zeroed) gets the columns of `from` (gather), or `from` columns are added back (scatter).
    template<class T>
    tensor<T> move_blocks(const tensor<T>& from, const shape_t& to_shape, const std::vector<std::ptrdiff_t>& map,
                          std::size_t batch, std::size_t volume, bool gather) {
        tensor<T> to = tensor<T>::zeros(to_shape);
        if (to.size() == 0 || from.size() == 0) return to;
        const tensor<T> source = cognitive::detail::packed(from);
        const auto read = source.request_read();
        auto write = to.request_write();
        const T* in = read.data() + source.offset();
        T* out = write.data();
        for (std::size_t n = 0; n < batch; ++n) {
            for (std::size_t i = 0; i < map.size(); ++i) {
                if (map[i] < 0) continue;
                const std::size_t image = n * volume + static_cast<std::size_t>(map[i]);
                const std::size_t column = n * map.size() + i;
                if (gather) out[column] = in[image];
                else out[image] += in[column];
            }
        }
        return to;
    }
}
