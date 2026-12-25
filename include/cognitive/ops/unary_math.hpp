#pragma once

#include <array>
#include <cmath>
#include <limits>
#include <string_view>
#include <type_traits>

#include <cognitive/kernel/native/unary_math.hpp>
#include <cognitive/autograd/record.hpp>
#include <cognitive/backend/tags.hpp>
#include <cognitive/ops/arithmetic.hpp>
#include <cognitive/backend/elementwise_dispatch.hpp>
#include <cognitive/kernel/native/functors.hpp>
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/properties/numeric_traits.hpp>
#include <cognitive/tensor/core.hpp>
#include <cognitive/kernel/impl/unary_math.hpp>

/**
 * @file unary_math.hpp
 * @brief abs, sign, square, sqrt, exp, log (free function: `ln`), floor, ceil, trunc, round.
 *
 * Each exists as a member (`t.abs()`), as a free function (`cognitive::abs(t)`)
 * and with a backend (`abs<backend::onednn>(t)`). On `automatic`, large packed
 * `float` tensors go to oneDNN for abs, square, sqrt, exp and log; everything
 * else, and every other element type, runs the generic loop.
 *
 * Element types: `abs` needs `T{}`, `x < 0`, `-x`; `sign` also `T{1}`;
 * `square` needs `*`; the rest need a fractional number. `float`, `double`
 * and `long double` call the standard function, any other fractional type
 * computes through `long double`.
 *
 * Gradients: abs -> sign(x), square -> 2x, sqrt -> 1 / (2 sqrt x), exp -> exp x,
 * log -> 1 / x. `sign`, `floor`, `ceil`, `trunc` and `round` are piecewise
 * constant, so their gradient is zero.
 */

namespace cognitive {
    template<backend::selector B = backend::automatic, typename T> requires properties::can_abs<T>
    tensor<T> abs(const tensor<T>& a) {
        return detail::math_unary<B>(a, functor::abs{}, "abs()", "Abs", autograd::saved_values::input, [](const T& x, const T&) {
            return x < T{} ? static_cast<T>(-T{1}) : (T{} < x ? T{1} : T{});
        });
    }

    template<backend::selector B = backend::automatic, typename T> requires properties::can_sign<T>
    tensor<T> sign(const tensor<T>& a) {
        return detail::math_unary<B>(a, functor::sign{}, "sign()", "Sign", autograd::saved_values::none, [](const T&, const T&) { return T{}; });
    }

    template<backend::selector B = backend::automatic, typename T> requires properties::can_square<T>
    tensor<T> square(const tensor<T>& a) {
        return detail::math_unary<B>(a, functor::square{}, "square()", "Square", autograd::saved_values::input,
                                     [](const T& x, const T&) { return static_cast<T>(x + x); });
    }

    template<backend::selector B = backend::automatic, typename T> requires properties::can_float_math<T>
    tensor<T> sqrt(const tensor<T>& a) {
        return detail::math_unary<B>(a, functor::sqrt{}, "sqrt()", "Sqrt", autograd::saved_values::output,
                                     [](const T&, const T& y) { return static_cast<T>(T{1} / (y + y)); });
    }

    template<backend::selector B = backend::automatic, typename T> requires properties::can_float_math<T>
    tensor<T> exp(const tensor<T>& a) {
        return detail::math_unary<B>(a, functor::exp{}, "exp()", "Exp", autograd::saved_values::output, [](const T&, const T& y) { return y; });
    }

    /// Natural logarithm. The free function is `ln` because `cognitive::log` is the namespace of the
    /// report system; the member is `t.log()` as usual.
    template<backend::selector B = backend::automatic, typename T> requires properties::can_float_math<T>
    tensor<T> ln(const tensor<T>& a) {
        return detail::math_unary<B>(a, functor::log{}, "log()", "Log", autograd::saved_values::input,
                                     [](const T& x, const T&) { return static_cast<T>(T{1} / x); });
    }

    template<backend::selector B = backend::automatic, typename T> requires properties::can_float_math<T>
    tensor<T> floor(const tensor<T>& a) {
        return detail::math_unary<B>(a, functor::floor{}, "floor()", "Floor", autograd::saved_values::none, [](const T&, const T&) { return T{}; });
    }
    template<backend::selector B = backend::automatic, typename T> requires properties::can_float_math<T>
    tensor<T> ceil(const tensor<T>& a) {
        return detail::math_unary<B>(a, functor::ceil{}, "ceil()", "Ceil", autograd::saved_values::none, [](const T&, const T&) { return T{}; });
    }
    template<backend::selector B = backend::automatic, typename T> requires properties::can_float_math<T>
    tensor<T> trunc(const tensor<T>& a) {
        return detail::math_unary<B>(a, functor::trunc{}, "trunc()", "Trunc", autograd::saved_values::none, [](const T&, const T&) { return T{}; });
    }
    /// Rounds half to even, like numpy.
    template<backend::selector B = backend::automatic, typename T> requires properties::can_float_math<T>
    tensor<T> round(const tensor<T>& a) {
        return detail::math_unary<B>(a, functor::round{}, "round()", "Round", autograd::saved_values::none, [](const T&, const T&) { return T{}; });
    }

    template<typename T> tensor<T> tensor<T>::abs() const requires properties::can_abs<T> { return cognitive::abs(*this); }
    template<typename T> tensor<T> tensor<T>::sign() const requires properties::can_sign<T> { return cognitive::sign(*this); }
    template<typename T> tensor<T> tensor<T>::square() const requires properties::can_square<T> { return cognitive::square(*this); }
    template<typename T> tensor<T> tensor<T>::sqrt() const requires properties::can_float_math<T> { return cognitive::sqrt(*this); }
    template<typename T> tensor<T> tensor<T>::exp() const requires properties::can_float_math<T> { return cognitive::exp(*this); }
    template<typename T> tensor<T> tensor<T>::log() const requires properties::can_float_math<T> { return cognitive::ln(*this); }
    template<typename T> tensor<T> tensor<T>::floor() const requires properties::can_float_math<T> { return cognitive::floor(*this); }
    template<typename T> tensor<T> tensor<T>::ceil() const requires properties::can_float_math<T> { return cognitive::ceil(*this); }
    template<typename T> tensor<T> tensor<T>::trunc() const requires properties::can_float_math<T> { return cognitive::trunc(*this); }
    template<typename T> tensor<T> tensor<T>::round() const requires properties::can_float_math<T> { return cognitive::round(*this); }
}
