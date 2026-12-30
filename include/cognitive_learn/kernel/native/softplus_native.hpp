#pragma once

#include <cmath>
#include <type_traits>

#include <cognitive/kernel/native/elementwise.hpp>      // detail::map_apply
#include <cognitive/kernel/native/unary_extra.hpp>      // functor::detail_extra::apply
#include <cognitive/tensor/core.hpp>
#include <cognitive_learn/module.hpp>

/**
 * @file kernel/native/softplus_native.hpp
 * @brief Built-in softplus loop.
 */

namespace cognitive::learn::activation::detail {
    /// `log(1 + exp(x))` of one value, as `max(x, 0) + log1p(exp(-|x|))` so that a large |x| does not overflow.
    template<class T>
    T softplus_value(const T& x) {
        return cognitive::functor::detail_extra::apply(x, [](const auto& v) {
            using F = std::remove_cvref_t<decltype(v)>;
            return (v < F{0} ? F{0} : v) + std::log1p(std::exp(-std::abs(v)));   // NaN stays NaN
        });
    }

    /// Generic loop: `out = softplus(a)`, any element type and any strides.
    template<typename T>
    tensor<T> softplus_native(const tensor<T>& a) {
        return cognitive::detail::map_apply(a, [](const T& x) { return softplus_value(x); });
    }
}
