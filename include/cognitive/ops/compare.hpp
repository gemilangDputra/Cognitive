#pragma once

#include <cognitive/kernel/native/elementwise.hpp>
#include <cognitive/properties/is_can_compare.hpp>
#include <cognitive/properties/is_like_tensor.hpp>
#include <cognitive/tensor/core.hpp>

/**
 * @file compare.hpp
 * @brief Element-wise `== != < > <= >=`: they give a `tensor<bool>`.
 *
 * Both operands broadcast like in arithmetic. A scalar operand is compared
 * as it is (`tensor<int> < 2.5` compares each element with 2.5, nothing is
 * truncated). The result is a fresh tensor that never takes part in
 * autograd. A tensor has no `operator bool`: reduce with `all()` / `any()`.
 */

namespace cognitive {
#define COGNITIVE_COMPARE_OPERATOR(SYMBOL, CONCEPT)                                                \
    template<typename T>                                                                           \
        requires properties::CONCEPT<T>                                                            \
    tensor<bool> operator SYMBOL(const tensor<T>& a, const tensor<T>& b) {                         \
        return detail::broadcast_map<bool>(                                                        \
            a, b, [](const T& x, const T& y) { return static_cast<bool>(x SYMBOL y); },            \
            "operator" #SYMBOL);                                                                   \
    }                                                                                              \
    template<typename T, typename S>                                                               \
        requires (!properties::tensor_like<S> && properties::CONCEPT<T, S>)                        \
    tensor<bool> operator SYMBOL(const tensor<T>& a, const S& s) {                                 \
        return detail::map_to<bool>(a, [&s](const T& x) { return static_cast<bool>(x SYMBOL s); });\
    }                                                                                              \
    template<typename T, typename S>                                                               \
        requires (!properties::tensor_like<S> && properties::CONCEPT<S, T>)                        \
    tensor<bool> operator SYMBOL(const S& s, const tensor<T>& a) {                                 \
        return detail::map_to<bool>(a, [&s](const T& x) { return static_cast<bool>(s SYMBOL x); });\
    }

    COGNITIVE_COMPARE_OPERATOR(==, can_equal)
    COGNITIVE_COMPARE_OPERATOR(!=, can_not_equal)
    COGNITIVE_COMPARE_OPERATOR(<,  can_less)
    COGNITIVE_COMPARE_OPERATOR(>,  can_greater)
    COGNITIVE_COMPARE_OPERATOR(<=, can_less_equal)
    COGNITIVE_COMPARE_OPERATOR(>=, can_greater_equal)
#undef COGNITIVE_COMPARE_OPERATOR
}
