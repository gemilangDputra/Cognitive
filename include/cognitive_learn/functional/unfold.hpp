#pragma once

/**
 * @file functional/unfold.hpp
 * @brief `functional::unfold` (sliding blocks to columns) and `fold` (its adjoint: columns summed back).
 *
 *     auto c = F::unfold(x, 3);                          // x {N, C, H, W} -> {N, C * 9, L}
 *     auto c = F::unfold(x, 3, 2, 1);                    // kernel, stride, padding (then dilation)
 *     auto y = F::fold(c, {H, W}, 3, 2, 1);              // {N, C * 9, L} -> {N, C, H, W}
 *     auto c = F::unfold(x, {.kernel = {2, 3}, .stride = {1, 2}});
 *     auto c = F::unfold_nd<1>(x, {.kernel = {3}});      // 1, 2 or 3 spatial dimensions
 *
 * Without a batch dimension, {C, spatial...} gives {C * K, L}, and the reverse. A column holds one block in
 * row-major order, channel first; blocks are numbered in row-major order of their position, `L` in total,
 * with `(size + 2 * padding - dilation * (kernel - 1) - 1) / stride + 1` positions per dimension. Padding
 * reads zeros in `unfold` and is discarded by `fold`.
 *
 * `fold` adds overlapping values, so `fold(unfold(x))` is `x` times the number of blocks covering each element
 * (`fold(unfold(ones))` gives that number). Both have autograd; the gradient of one is the other.
 */

#include <array>
#include <cstddef>
#include <string>
#include <vector>

#include <cognitive_learn/functional/unfold_plan.hpp>
#include <cognitive_learn/kernel/native/unfold_native.hpp>
#include <cognitive/autograd/record.hpp>
#include <cognitive/geometry/text.hpp>
#include <cognitive/log/report.hpp>
#include <cognitive/kernel/native/elementwise.hpp>      // detail::packed
#include <cognitive/tensor/core.hpp>
#include <cognitive_learn/module.hpp>
#include <cognitive_learn/kernel/impl/unfold.hpp>

namespace cognitive::learn::functional {

    /// {N, C, spatial...} -> {N, C * prod(kernel), L} for `D` spatial dimensions.
    template<std::size_t D, typename T, device::kind V = device::kind::cpu>
    tensor<T, V> unfold_nd(const tensor<T, V>& x, const unfold_options<D>& options) {
        static_assert(D >= 1, "unfold needs at least one spatial dimension");
        const bool batched = x.ndim() == D + 2;
        if (!batched && x.ndim() != D + 1) {
            log::raise<log::code::unfold_invalid>("unfold()", "the input needs {N, C, spatial...} or {C, spatial...} with " +
                                                  std::to_string(D) + " spatial dimension(s), got " + shape_text(x.shape()));
        }
        const std::size_t first = batched ? 1 : 0;
        const std::size_t batch = batched ? x.shape()[0] : 1, channels = x.shape()[first];
        std::array<std::size_t, D> size{};
        std::size_t volume = channels;
        for (std::size_t d = 0; d < D; ++d) volume *= size[d] = x.shape()[first + 1 + d];
        std::size_t cells = 0, blocks = 0;
        auto map = detail::block_map<D>(channels, size, options, cells, blocks, "unfold()");
        const shape_t shape = batched ? shape_t{batch, channels * cells, blocks} : shape_t{channels * cells, blocks};
        tensor<T, V> out = detail::move_blocks(x, shape, map, batch, volume, true);
        detail::record_blocks(out, x, std::move(map), batch, volume, true);
        return out;
    }

    /// {N, C * prod(kernel), L} -> {N, C, output_size...}; overlapping values are added.
    template<std::size_t D, typename T, device::kind V = device::kind::cpu>
    tensor<T, V> fold_nd(const tensor<T, V>& x, const std::array<std::size_t, D>& output_size, const unfold_options<D>& options) {
        static_assert(D >= 1, "fold needs at least one spatial dimension");
        const bool batched = x.ndim() == 3;
        if (!batched && x.ndim() != 2) {
            log::raise<log::code::unfold_invalid>("fold()", "the input needs {N, C * K, L} or {C * K, L}, got " + shape_text(x.shape()));
        }
        const std::size_t batch = batched ? x.shape()[0] : 1;
        const std::size_t rows = x.shape()[batched ? 1 : 0], columns = x.shape()[batched ? 2 : 1];
        std::size_t cells = 1;
        for (std::size_t d = 0; d < D; ++d) cells *= options.kernel[d];
        if (cells == 0 || rows % cells != 0) {
            log::raise<log::code::unfold_invalid>("fold()", std::to_string(rows) + " rows are not a multiple of the " +
                                                  std::to_string(cells) + " kernel cells");
        }
        const std::size_t channels = rows / cells;
        std::size_t blocks = 0;
        auto map = detail::block_map<D>(channels, output_size, options, cells, blocks, "fold()");
        if (blocks != columns) {
            log::raise<log::code::unfold_invalid>("fold()", "these sizes give " + std::to_string(blocks) +
                                                  " blocks but the input has " + std::to_string(columns));
        }
        std::size_t volume = channels;
        shape_t shape = batched ? shape_t{batch, channels} : shape_t{channels};
        for (std::size_t d = 0; d < D; ++d) {
            volume *= output_size[d];
            shape.push_back(output_size[d]);
        }
        tensor<T, V> out = detail::move_blocks(x, shape, map, batch, volume, false);
        detail::record_blocks(out, x, std::move(map), batch, volume, false);
        return out;
    }

    /// Two-dimensional `unfold` with an options struct.
    template<typename T, device::kind V = device::kind::cpu>
    tensor<T, V> unfold(const tensor<T, V>& x, const unfold_options<2>& options) { return unfold_nd<2>(x, options); }

    /// Two-dimensional `unfold`; each number is used in both dimensions.
    template<typename T, device::kind V = device::kind::cpu>
    tensor<T, V> unfold(const tensor<T, V>& x, std::size_t kernel, std::size_t stride = 1, std::size_t padding = 0,
                     std::size_t dilation = 1) {
        using O = unfold_options<2>;
        return unfold_nd<2>(x, O{O::filled(kernel), O::filled(stride), O::filled(padding), O::filled(dilation)});
    }

    template<typename T, device::kind V = device::kind::cpu>
    tensor<T, V> fold(const tensor<T, V>& x, const std::array<std::size_t, 2>& output_size, const unfold_options<2>& options) {
        return fold_nd<2>(x, output_size, options);
    }

    template<typename T, device::kind V = device::kind::cpu>
    tensor<T, V> fold(const tensor<T, V>& x, const std::array<std::size_t, 2>& output_size, std::size_t kernel,
                   std::size_t stride = 1, std::size_t padding = 0, std::size_t dilation = 1) {
        using O = unfold_options<2>;
        return fold_nd<2>(x, output_size, O{O::filled(kernel), O::filled(stride), O::filled(padding), O::filled(dilation)});
    }
}
