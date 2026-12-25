#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

#include <cognitive/kernel/native/extreme_order.hpp>
#include <cognitive/kernel/native/reduce_dim.hpp>
#include <cognitive/geometry/validate.hpp>
#include <cognitive/tensor/core.hpp>
#include <cognitive/kernel/impl/arg_extrema.hpp>

/**
 * @file arg_extrema.hpp
 * @brief argmax() / argmin(), over everything or along one dimension.
 *
 * Only `T < T` is needed, the same rule as `max` / `min`: the first of equal elements wins, and a NaN beats
 * every number: if there is one, the result is the index of the first NaN (kernel/native/extreme_order.hpp). The result is a `tensor<std::int64_t>` and carries no gradient. Without a
 * `dim` the index counts into the flattened tensor in row-major order, whatever its strides.
 */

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
