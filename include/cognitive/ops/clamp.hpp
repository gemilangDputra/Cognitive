#pragma once

#include <array>
#include <limits>
#include <type_traits>

#include <cognitive/autograd/record.hpp>
#include <cognitive/backend/tags.hpp>
#include <cognitive/ops/arithmetic.hpp>
#include <cognitive/backend/elementwise_dispatch.hpp>
#include <cognitive/kernel/native/functors.hpp>
#include <cognitive/ops/pairwise.hpp>
#include <cognitive/properties/is_can_cast.hpp>
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/tensor/core.hpp>
#include <cognitive/kernel/impl/clamp.hpp>

/**
 * @file clamp.hpp
 * @brief `clamp(x, lo, hi)`, `clamp_min`, `clamp_max`.
 *
 * `min(max(x, lo), hi)`, so `lo > hi` gives `hi` (numpy `clip`). Needs only
 * `T < T`. With scalar bounds the gradient is 1 where `lo <= x <= hi` and 0
 * outside; with tensor bounds the call is `minimum(maximum(x, lo), hi)`, so the
 * gradient also reaches the bounds (and is split in half on ties).
 * oneDNN runs the two-sided scalar form on large packed `float` tensors; Eigen runs all three
 * forms (`float` / `double`, a NaN stays NaN).
 */

namespace cognitive {
    /// Bounds are converted to `T` (`clamp(x, 0, 1)` works for a `tensor<float>`).
    template<backend::selector B = backend::automatic, typename T> requires properties::can_order<T>
    tensor<T> clamp(const tensor<T>& a, const std::type_identity_t<T>& lo, const std::type_identity_t<T>& hi) {
        return detail::clamp_impl<B, true, true>(a, lo, hi, "clamp()");
    }
    template<backend::selector B = backend::automatic, typename T> requires properties::can_order<T>
    tensor<T> clamp_min(const tensor<T>& a, const std::type_identity_t<T>& lo) {
        return detail::clamp_impl<B, true, false>(a, lo, lo, "clamp_min()");
    }
    template<backend::selector B = backend::automatic, typename T> requires properties::can_order<T>
    tensor<T> clamp_max(const tensor<T>& a, const std::type_identity_t<T>& hi) {
        return detail::clamp_impl<B, false, true>(a, hi, hi, "clamp_max()");
    }
    /// Tensor bounds (broadcast): `minimum(maximum(x, lo), hi)`.
    template<backend::selector B = backend::automatic, typename T> requires properties::can_order<T>
    tensor<T> clamp(const tensor<T>& a, const tensor<T>& lo, const tensor<T>& hi) {
        return minimum<B>(maximum<B>(a, lo), hi);
    }

    template<typename T>
    tensor<T> tensor<T>::clamp(const T& lo, const T& hi) const requires properties::can_order<T> {
        return cognitive::clamp(*this, lo, hi);
    }
    template<typename T>
    tensor<T> tensor<T>::clamp_min(const T& lo) const requires properties::can_order<T> {
        return cognitive::clamp_min(*this, lo);
    }
    template<typename T>
    tensor<T> tensor<T>::clamp_max(const T& hi) const requires properties::can_order<T> {
        return cognitive::clamp_max(*this, hi);
    }
}
