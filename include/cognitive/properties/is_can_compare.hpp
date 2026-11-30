#pragma once

#include <concepts>

/**
 * @file is_can_compare.hpp
 * @brief Duck-typing concepts for comparisons and boolean logic.
 *
 * Same idea as `is_can_binary.hpp`: `A op B` must compile and give
 * something usable as a `bool`. Every comparison is its own concept, so a type
 * that only has `<` (all that `max()` / `min()` need) works with those.
 */

namespace cognitive::properties {
    /// `a == b` compiles and can be used as a bool.
    template<class A, class B = A>
    concept can_equal = requires(const A& a, const B& b) {
        { a == b } -> std::convertible_to<bool>;
    };

    /// `a < b` compiles and can be used as a bool.
    template<class A, class B = A>
    concept can_less = requires(const A& a, const B& b) {
        { a < b } -> std::convertible_to<bool>;
    };

    /// `a != b` compiles and can be used as a bool.
    template<class A, class B = A>
    concept can_not_equal = requires(const A& a, const B& b) {
        { a != b } -> std::convertible_to<bool>;
    };

    /// `a > b` compiles and can be used as a bool.
    template<class A, class B = A>
    concept can_greater = requires(const A& a, const B& b) {
        { a > b } -> std::convertible_to<bool>;
    };

    /// `a <= b` compiles and can be used as a bool.
    template<class A, class B = A>
    concept can_less_equal = requires(const A& a, const B& b) {
        { a <= b } -> std::convertible_to<bool>;
    };

    /// `a >= b` compiles and can be used as a bool.
    template<class A, class B = A>
    concept can_greater_equal = requires(const A& a, const B& b) {
        { a >= b } -> std::convertible_to<bool>;
    };

    /// The value has a truth value (`static_cast<bool>(x)`): what `all()`,
    /// `any()`, `&&` and `||` ask of an element.
    template<class T>
    concept truthy = requires(const T& x) { static_cast<bool>(x); };

    /// `!a` compiles and can be used as a bool.
    template<class T>
    concept can_not = requires(const T& a) {
        { !a } -> std::convertible_to<bool>;
    };

    /// Bitwise `& | ^`, giving something convertible to `R`.
    template<class A, class B = A, class R = A>
    concept can_bit_and = requires(const A& a, const B& b) { { a & b } -> std::convertible_to<R>; };
    template<class A, class B = A, class R = A>
    concept can_bit_or = requires(const A& a, const B& b) { { a | b } -> std::convertible_to<R>; };
    template<class A, class B = A, class R = A>
    concept can_bit_xor = requires(const A& a, const B& b) { { a ^ b } -> std::convertible_to<R>; };
}
