#pragma once

/**
 * @file activation/gelu.hpp
 * @brief Gaussian error linear unit, the exact (erf) form: `gelu(x) = x * Phi(x) = 0.5 x (1 + erf(x / sqrt 2))`.
 *
 *     cognitive::learn::activation::gelu(x)
 *     cognitive::learn::activation::gelu<backend::onednn>(x)    a named backend (strict)
 *
 * Element type: a fractional number (same rule as `sqrt`).
 * Backends: oneDNN (eltwise gelu_erf) runs it on large packed `float` tensors under `automatic`,
 * the generic loop otherwise. There is no Eigen kernel (Eigen has no erf in its core), so an
 * explicit `backend::eigen` reports an error.
 * Gradient: Phi(x) + x phi(x).
 */

#include <cmath>
#include <type_traits>

#include <cognitive/backend/algorithms.hpp>   // unary_alg
#include <cognitive/backend/selection.hpp>    // selector, automatic
#include <cognitive/ops/unary_extra.hpp>      // functor::detail_extra::apply
#include <cognitive/ops/unary_math.hpp>       // detail::math_unary
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/tensor/core.hpp>
#include <cognitive_learn/module.hpp>

namespace cognitive::learn::activation {
    namespace detail {
        /// Exact GELU, `0.5 x (1 + erf(x / sqrt 2))`.
        struct gelu {
            static constexpr backend::unary_alg alg = backend::unary_alg::gelu_erf;
            template<class T> T operator()(const T& x) const {
                return cognitive::functor::detail_extra::apply(x, [](const auto& v) {
                    using F = std::remove_cvref_t<decltype(v)>;
                    return F{1} / F{2} * v * (F{1} + std::erf(v / std::sqrt(F{2})));
                });
            }
        };
    }

    /// Exact GELU, `x * Phi(x)`. oneDNN (eltwise gelu_erf) runs it on large packed `float` tensors under `automatic`.
    template<backend::selector B = backend::automatic, typename T> requires properties::can_float_math<T>
    tensor<T> gelu(const tensor<T>& a) {
        return cognitive::detail::math_unary<B>(a, detail::gelu{}, "gelu()", "Gelu", autograd::saved_values::input, [](const T& x, const T& y) {
            (void)y;
            using F = long double;
            const F v = static_cast<F>(x);
            const F cdf = F{1} / F{2} * (F{1} + std::erf(v / std::sqrt(F{2})));
            const F pdf = std::exp(-v * v / F{2}) / std::sqrt(F{2} * 3.14159265358979323846L);
            return static_cast<T>(cdf + v * pdf);
        });
    }
}
