#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <tuple>
#include <vector>

#include <cognitive/geometry/geometry.hpp>

namespace cognitive::detail {
    /// One array taking part in a walk: its strides and its first element.
    struct operand {
        const shape_t* stride;
        std::size_t base;
    };

    /**
     * @brief Visits every element position of N strided arrays in lock-step.
     *
     * All arrays share `shape` and are walked in logical (C) order. Calls
     * `fn(offset_0, ..., offset_{N-1})` once per element. The innermost
     * dimension runs as a tight loop; the outer ones advance like an
     * odometer. A 0-d shape has exactly one element.
     *
     * @code
     *   for_each_offset(shape, [&](size_t i, size_t o) { out[o] = in[i]; },
     *                   operand{&in_stride, in_base}, operand{&out_stride, 0});
     * @endcode
     */
    template<typename Fn, std::same_as<operand>... Ops>
    void for_each_offset(const shape_t& shape, Fn&& fn, Ops... ops) {
        constexpr std::size_t N = sizeof...(Ops);
        if (numel_unchecked(shape) == 0) return;

        const std::array<operand, N> arrays{ops...};
        std::array<std::size_t, N> offset;
        for (std::size_t i = 0; i < N; ++i) offset[i] = arrays[i].base;

        if (shape.empty()) {
            std::apply(fn, offset);
            return;
        }

        const std::size_t last = shape.size() - 1;
        std::array<std::size_t, N> inner;
        for (std::size_t i = 0; i < N; ++i) inner[i] = (*arrays[i].stride)[last];

        std::vector<std::size_t> index(last, 0);
        for (;;) {
            auto at = offset;
            for (std::size_t k = 0; k < shape[last]; ++k) {
                std::apply(fn, at);
                for (std::size_t i = 0; i < N; ++i) at[i] += inner[i];
            }

            // Advance the outer dimensions (odometer, last of them fastest).
            std::size_t d = last;
            for (;;) {
                if (d == 0) return;
                --d;
                ++index[d];
                for (std::size_t i = 0; i < N; ++i) offset[i] += (*arrays[i].stride)[d];
                if (index[d] < shape[d]) break;
                for (std::size_t i = 0; i < N; ++i) offset[i] -= (*arrays[i].stride)[d] * shape[d];
                index[d] = 0;
            }
        }
    }
}
