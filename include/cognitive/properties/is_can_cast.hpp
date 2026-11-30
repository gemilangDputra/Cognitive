#pragma once

#include <concepts>
#include <ostream>

/**
 * @file is_can_cast.hpp
 * @brief Duck-typing concepts about conversions and printing.
 */

namespace cognitive::properties {
    /// `static_cast<To>(from)` compiles.
    template<class From, class To>
    concept can_cast = requires(const From& from) {
        static_cast<To>(from);
    };

    /// `os << value` compiles (used by the printer).
    template<class T>
    concept can_print = requires(std::ostream& os, const T& value) {
        { os << value } -> std::same_as<std::ostream&>;
    };

    /**
     * Behaviour probe: a half survives a round trip through `T`
     * (`double` keeps it, `int` and `bool` do not). Needs constexpr
     * conversions; a type whose conversions are not constexpr counts as
     * "does not keep a fraction".
     */
    template<class T>
    concept keeps_fraction = can_cast<long double, T> && can_cast<T, long double> &&
        requires {
            requires static_cast<long double>(static_cast<T>(0.5L)) == 0.5L;
        };
}
