#pragma once

#include <concepts>

#include <cognitive/properties/is_can_binary.hpp>
#include <cognitive/properties/is_can_compare.hpp>
#include <cognitive/properties/is_can_unary.hpp>
#include <cognitive/properties/is_number_like.hpp>

/**
 * @file is_can_math.hpp
 * @brief Duck-typing concepts for `abs`, `sign`, `clamp`, `sqrt`, `exp`, ...
 *
 * Same rule as everywhere: ask what the type can do, not what it is.
 */

namespace cognitive::properties {
    /// `a < b`: what `maximum`, `minimum` and `clamp` need.
    template<class T>
    concept can_order = can_less<T>;

    /// A zero (`T{}`), `x < 0` and `-x`: what `abs` needs.
    template<class T>
    concept can_abs = std::default_initializable<T> && can_less<T> && can_neg<T>;

    /// `abs` plus a one: what `sign` needs.
    template<class T>
    concept can_sign = can_abs<T> && requires { T{1}; };

    /// `x * x`.
    template<class T>
    concept can_square = can_mul<T>;

    /// What `sqrt`, `exp`, `log`, `floor`, ... need: a number that keeps
    /// fractions. `float`, `double` and `long double` call the standard
    /// function directly; any other type goes through `long double`.
    template<class T>
    concept can_float_math = fractional_number<T>;
}
