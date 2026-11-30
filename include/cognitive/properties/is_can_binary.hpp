#pragma once

#include <concepts>

/**
 * @file is_can_binary.hpp
 * @brief Duck-typing concepts for the four binary arithmetic operators.
 *
 * The library never asks "is it a number?"; it asks "does `a + b` compile and
 * give something convertible to `R`?". A function is therefore available
 * exactly when the type can do what the function needs (a
 * `tensor<std::string>` can be added, but not multiplied):
 *
 *     properties::can_add<std::string>   // true
 *     properties::can_mul<std::string>   // false
 *
 * `A op B -> R`: for `tensor + scalar` the operands differ, so each concept
 * takes (left, right, result) and defaults both to the first parameter.
 */

namespace cognitive::properties {
    template<class A, class B = A, class R = A>
    concept can_add = requires(const A& a, const B& b) {
        { a + b } -> std::convertible_to<R>;
    };

    template<class A, class B = A, class R = A>
    concept can_sub = requires(const A& a, const B& b) {
        { a - b } -> std::convertible_to<R>;
    };

    template<class A, class B = A, class R = A>
    concept can_mul = requires(const A& a, const B& b) {
        { a * b } -> std::convertible_to<R>;
    };

    template<class A, class B = A, class R = A>
    concept can_div = requires(const A& a, const B& b) {
        { a / b } -> std::convertible_to<R>;
    };
}
