#pragma once

#include <array>
#include <cmath>
#include <limits>
#include <string_view>
#include <type_traits>

#include <cognitive/autograd/record.hpp>
#include <cognitive/backend/tags.hpp>
#include <cognitive/ops/arithmetic.hpp>
#include <cognitive/ops/elementwise_dispatch.hpp>
#include <cognitive/ops/functors.hpp>
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/properties/numeric_traits.hpp>
#include <cognitive/tensor/core.hpp>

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

namespace cognitive::functor {
    struct abs {
        static constexpr backend::eigen_unary eigen_op = backend::eigen_unary::abs;
        static constexpr backend::unary_alg alg = backend::unary_alg::abs;
        static constexpr bool checks_integers = true;
        template<class T> T operator()(const T& x) const {
            if constexpr (std::is_floating_point_v<T>) return static_cast<T>(std::fabs(x));
            else if constexpr (std::is_unsigned_v<T>) return x;
            else return x < T{} ? checked::neg(x, "abs()") : x;   // abs(INT_MIN) is an overflow error
        }
    };
    struct sign {
        static constexpr backend::eigen_unary eigen_op = backend::eigen_unary::sign;
        template<class T> T operator()(const T& x) const {
            if (properties::is_nan(x)) return x;
            if constexpr (std::is_unsigned_v<T>) return T{} < x ? T{1} : T{};
            else return x < T{} ? static_cast<T>(-T{1}) : (T{} < x ? T{1} : T{});
        }
    };
    struct square {
        static constexpr backend::eigen_unary eigen_op = backend::eigen_unary::square;
        static constexpr backend::unary_alg alg = backend::unary_alg::square;
        static constexpr bool checks_integers = true;
        template<class T> T operator()(const T& x) const { return checked::mul(x, x, "square()"); }
    };

#define COGNITIVE_FLOAT_FUNCTOR(NAME, STD_FN, ALG)                                                 \
    struct NAME {                                                                                  \
        static constexpr backend::eigen_unary eigen_op = backend::eigen_unary::NAME;               \
        static constexpr backend::unary_alg alg = backend::unary_alg::ALG;                         \
        template<class T> T operator()(const T& x) const {                                         \
            if constexpr (std::is_floating_point_v<T>) return static_cast<T>(std::STD_FN(x));      \
            else return static_cast<T>(std::STD_FN(static_cast<long double>(x)));                  \
        }                                                                                          \
    };
    COGNITIVE_FLOAT_FUNCTOR(sqrt,  sqrt,      sqrt)
    COGNITIVE_FLOAT_FUNCTOR(exp,   exp,       exp)
    COGNITIVE_FLOAT_FUNCTOR(log,   log,       log)
    COGNITIVE_FLOAT_FUNCTOR(floor, floor,     none)
    COGNITIVE_FLOAT_FUNCTOR(ceil,  ceil,      none)
    COGNITIVE_FLOAT_FUNCTOR(trunc, trunc,     none)
    COGNITIVE_FLOAT_FUNCTOR(round, nearbyint, none)   // half to even, like numpy
#undef COGNITIVE_FLOAT_FUNCTOR
}

namespace cognitive::detail {
    /**
     * @brief `out = fwd(a)` on backend `B`, recorded for autograd.
     *
     * `slope(x, y)` is the derivative at input `x` with output `y`, element by element. `saved` says which of
     * the two it reads, so only those are checked for in-place changes before the backward runs.
     */
    template<backend::selector B, typename T, typename Fwd, typename Slope>
    tensor<T> math_unary(const tensor<T>& a, Fwd fwd, std::string_view where, const char* name,
                         autograd::saved_values saved, Slope slope) {
        tensor<T> out = unary_apply<B>(a, fwd, functor::unary_alg_of<Fwd>(), where);
        if constexpr (autograd::differentiable<T>) {
            if (autograd::needs_graph(a)) {
                const bool read_x = saved == autograd::saved_values::input || saved == autograd::saved_values::both;
                const bool read_y = saved == autograd::saved_values::output || saved == autograd::saved_values::both;
                autograd::record(out, name, std::array{&a}, {read_x ? &a : nullptr, read_y ? &out : nullptr},
                                 [a, y = out.detach(), slope](const tensor<T>& g) {
                    autograd::grad_list<T> r;
                    r.emplace_back(g * broadcast_map<T>(a, y, slope, "backward()"));
                    return r;
                });
            }
        }
        return out;
    }
}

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
