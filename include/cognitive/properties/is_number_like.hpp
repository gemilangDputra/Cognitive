#pragma once

#include <cstddef>

#include <cognitive/properties/is_can_binary.hpp>
#include <cognitive/properties/is_can_cast.hpp>
#include <cognitive/properties/is_can_compare.hpp>
#include <cognitive/properties/is_can_unary.hpp>

/**
 * @file is_number_like.hpp
 * @brief "Number-like" is defined by behaviour, not by `std::is_arithmetic`.
 *
 * No concept or `requires` clause in the library asks `std::is_arithmetic` /
 * `is_floating_point`: "number-like" and "fractional" are defined by behaviour
 * (it converts to and from a real number, it does arithmetic, it keeps a half),
 * so a user-defined fixed-point or dual-number type is accepted as long as it
 * behaves that way. The built-in types do get faster code paths inside the
 * functions (`if constexpr`), but every other type has a generic path, and the
 * two facts that operators cannot show ("can it be NaN?", "what is its epsilon?")
 * come from `numeric_traits<T>` (numeric_traits.hpp), not from `std::numeric_limits`.
 */

namespace cognitive::properties {
    /// Behaves like a number: converts to and from a real number, has `0` and
    /// `1`, `+ - *`, `==` and `<`. Built-in integers, floats, and any
    /// user-defined number type qualify; `std::string` does not.
    template<class T>
    concept number_like =
        can_cast<T, long double> && can_cast<long double, T> &&
        requires { T{0}; T{1}; } &&
        can_add<T> && can_sub<T> && can_mul<T> &&
        can_equal<T> && can_less<T>;

    /// A number that also keeps fractions and supports `/` and unary `-`:
    /// what `rand`, `randn` and autograd need.
    template<class T>
    concept fractional_number =
        number_like<T> && can_div<T> && can_neg<T> && keeps_fraction<T>;

    /// A number that drops fractions and converts to and from a 64-bit
    /// integer: what `randint` needs.
    template<class T>
    concept whole_number =
        number_like<T> && !keeps_fraction<T> &&
        can_cast<T, unsigned long long> && can_cast<unsigned long long, T>;

    /// What `mean()` needs: `+`, `/`, and a count that converts to `T`.
    template<class T>
    concept can_mean = can_add<T> && can_div<T> && can_cast<std::size_t, T>;
}
