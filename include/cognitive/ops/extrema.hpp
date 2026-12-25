#pragma once

#include <array>
#include <memory>
#include <string_view>
#include <vector>

#include <cognitive/autograd/record.hpp>
#include <cognitive/ops/arithmetic.hpp>
#include <cognitive/kernel/native/elementwise.hpp>
#include <cognitive/kernel/native/extreme_order.hpp>
#include <cognitive/ops/reduce.hpp>
#include <cognitive/kernel/native/reduce_dim.hpp>
#include <cognitive/geometry/validate.hpp>
#include <cognitive/tensor/core.hpp>
#include <cognitive/kernel/impl/extrema.hpp>

/**
 * @file extrema.hpp
 * @brief max() / min(), over everything or along one dimension.
 *
 * Only `T < T` is needed. `better(candidate, best)` says whether the
 * candidate replaces the current best: `best < candidate` for max,
 * `candidate < best` for min. The first of equal elements wins.
 *
 * Gradients: `max()` / `min()` over everything share the gradient evenly
 * between tied elements; the `dim` versions send it to the element that won
 * (the first one).
 *
 * NaN: it beats every number wherever it sits (the first NaN of the scan wins), so `max()` / `min()` give NaN
 * when the input has one, like `maximum()` and `norm()` (kernel/native/extreme_order.hpp). The gradient of `max()` /
 * `min()` is then shared between the NaN elements.
 */

namespace cognitive {
    template<typename T>
    tensor<T> tensor<T>::max() const requires properties::can_less<T> {
        return detail::extremum(*this, [](const T& candidate, const T& best) { return best < candidate; }, "max()", "Max");
    }

    template<typename T>
    tensor<T> tensor<T>::min() const requires properties::can_less<T> {
        return detail::extremum(*this, [](const T& candidate, const T& best) { return candidate < best; }, "min()", "Min");
    }

    template<typename T>
    tensor<T> tensor<T>::max(std::ptrdiff_t dim, bool keepdim) const requires properties::can_less<T> {
        return detail::extremum_dim(*this, dim, keepdim,
                                    [](const T& candidate, const T& best) { return best < candidate; }, "max()", "MaxDim");
    }

    template<typename T>
    tensor<T> tensor<T>::min(std::ptrdiff_t dim, bool keepdim) const requires properties::can_less<T> {
        return detail::extremum_dim(*this, dim, keepdim,
                                    [](const T& candidate, const T& best) { return candidate < best; }, "min()", "MinDim");
    }
}
