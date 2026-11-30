#pragma once

#include <array>
#include <limits>
#include <type_traits>

#include <cognitive/autograd/record.hpp>
#include <cognitive/backend/tags.hpp>
#include <cognitive/ops/arithmetic.hpp>
#include <cognitive/ops/elementwise_dispatch.hpp>
#include <cognitive/ops/pairwise.hpp>
#include <cognitive/properties/is_can_cast.hpp>
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/tensor/declaration.hpp>

/**
 * @file clamp.hpp
 * @brief `clamp(x, lo, hi)`, `clamp_min`, `clamp_max`.
 *
 * `min(max(x, lo), hi)`, so `lo > hi` gives `hi` (numpy `clip`). Needs only
 * `T < T`. With scalar bounds the gradient is 1 where `lo <= x <= hi` and 0
 * outside; with tensor bounds the call is `minimum(maximum(x, lo), hi)`, so the
 * gradient also reaches the bounds (and is split in half on ties).
 * oneDNN runs the two-sided scalar form on large packed `float` tensors.
 */

namespace cognitive::detail {
    /// `min(max(x, lo), hi)`; either bound may be skipped. `Alg`: use oneDNN's clip when both are given.
    template<backend::selector B, bool HasLo, bool HasHi, typename T>
    tensor<T> clamp_impl(const tensor<T>& a, const T& lo, const T& hi, std::string_view where) {
        const auto fwd = [&](const T& x) {
            T m = x;
            if constexpr (HasLo) { if (m < lo) m = lo; }
            if constexpr (HasHi) { if (hi < m) m = hi; }
            return m;
        };
        float alpha = 0, beta = 0;
        if constexpr (HasLo && HasHi && properties::can_cast<T, float>) {
            alpha = static_cast<float>(lo);
            beta = static_cast<float>(hi);
        }
        const backend::unary_alg alg = (HasLo && HasHi && !(hi < lo)) ? backend::unary_alg::clip : backend::unary_alg::none;
        tensor<T> out = unary_apply<B>(a, fwd, alg, where, alpha, beta);

        if constexpr (autograd::differentiable<T>) {
            if (autograd::needs_graph(a)) {
                autograd::record(out, "Clamp", std::array{&a}, [a, lo, hi](const tensor<T>& g) {
                    const auto inside = [&](const T& x, const T&) {
                        bool in = true;
                        if constexpr (HasLo) in = in && !(x < lo);
                        if constexpr (HasHi) in = in && !(hi < x);
                        return in ? T{1} : T{};
                    };
                    autograd::grad_list<T> r;
                    r.emplace_back(g * broadcast_map<T>(a, a, inside, "backward()"));
                    return r;
                });
            }
        }
        return out;
    }
}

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
