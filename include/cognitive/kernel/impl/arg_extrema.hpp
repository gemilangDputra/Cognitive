#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <cognitive/kernel/native/extreme_order.hpp>
#include <cognitive/kernel/native/reduce_dim.hpp>
#include <cognitive/geometry/validate.hpp>
#include <cognitive/tensor/core.hpp>

/**
 * @file arg_extrema.hpp
 * @brief Implementation behind cognitive/ops/arg_extrema.hpp: validation, kernel calls, autograd.
 */

namespace cognitive::detail {
    template<typename T, typename Better>
    tensor<std::int64_t> arg_extreme(const tensor<T>& t, Better better, std::string_view where) {
        if (t.size() == 0) log::raise<log::code::reduce_empty>(where, shape_text(t.shape()));
        const auto in = t.request_read();
        const T* p = in.data();
        std::size_t best_at = 0, best_index = 0, index = 0;
        bool first = true;
        for_each_offset(t.shape(),
                        [&](std::size_t i) {
                            if (first) { best_at = i; first = false; }
                            else if (extreme_replaces(p[i], p[best_at], better)) { best_at = i; best_index = index; }
                            ++index;
                        },
                        operand{&t.stride(), t.offset()});
        return tensor<std::int64_t>::full({}, static_cast<std::int64_t>(best_index));
    }

    template<typename T, typename Better>
    tensor<std::int64_t> arg_extreme_dim(const tensor<T>& t, std::ptrdiff_t dim, bool keepdim, Better better,
                                         std::string_view where) {
        const std::size_t d = shape::normalize_dim(dim, t.ndim(), where);
        const std::size_t length = t.shape()[d];
        const std::size_t lanes = numel_unchecked(without_dim(t.shape(), d));
        if (length == 0 && lanes > 0) log::raise<log::code::reduce_empty>(where, shape_text(t.shape()));
        return reduce_dim<std::int64_t>(t, d, keepdim, [&](const T* p, std::size_t step, std::size_t n) {
            std::size_t best = 0;
            for (std::size_t k = 1; k < n; ++k) {
                if (extreme_replaces(p[k * step], p[best * step], better)) best = k;
            }
            return static_cast<std::int64_t>(best);
        });
    }
}
