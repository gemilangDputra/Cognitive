#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

#include <cognitive/ops/extreme_order.hpp>
#include <cognitive/ops/reduce_dim.hpp>
#include <cognitive/shape/validate.hpp>
#include <cognitive/tensor/core.hpp>

/**
 * @file arg_extrema.hpp
 * @brief argmax() / argmin(), over everything or along one dimension.
 *
 * Only `T < T` is needed, the same rule as `max` / `min`: the first of equal elements wins, and a NaN beats
 * every number: if there is one, the result is the index of the first NaN (ops/extreme_order.hpp). The result is a `tensor<std::int64_t>` and carries no gradient. Without a
 * `dim` the index counts into the flattened tensor in row-major order, whatever its strides.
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

namespace cognitive {
    template<typename T>
    tensor<std::int64_t> tensor<T>::argmax() const requires properties::can_less<T> {
        return detail::arg_extreme(*this, [](const T& candidate, const T& best) { return best < candidate; }, "argmax()");
    }
    template<typename T>
    tensor<std::int64_t> tensor<T>::argmin() const requires properties::can_less<T> {
        return detail::arg_extreme(*this, [](const T& candidate, const T& best) { return candidate < best; }, "argmin()");
    }
    template<typename T>
    tensor<std::int64_t> tensor<T>::argmax(std::ptrdiff_t dim, bool keepdim) const requires properties::can_less<T> {
        return detail::arg_extreme_dim(*this, dim, keepdim,
                                       [](const T& candidate, const T& best) { return best < candidate; }, "argmax()");
    }
    template<typename T>
    tensor<std::int64_t> tensor<T>::argmin(std::ptrdiff_t dim, bool keepdim) const requires properties::can_less<T> {
        return detail::arg_extreme_dim(*this, dim, keepdim,
                                       [](const T& candidate, const T& best) { return candidate < best; }, "argmin()");
    }
}
