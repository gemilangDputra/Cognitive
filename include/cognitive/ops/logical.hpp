#pragma once

#include <cognitive/kernel/native/logical.hpp>
#include <cognitive/tensor/scalar.hpp>
#include <cognitive/kernel/native/elementwise.hpp>
#include <cognitive/kernel/native/reduce_dim.hpp>
#include <cognitive/properties/is_can_compare.hpp>
#include <cognitive/properties/is_like_tensor.hpp>
#include <cognitive/geometry/validate.hpp>
#include <cognitive/tensor/core.hpp>

/**
 * @file logical.hpp
 * @brief Boolean logic: `!`, `&&`, `||` (to `tensor<bool>`), `& | ^`, and `all()` / `any()`.
 *
 * `!`, `&&` and `||` look at the truth value of each element (`static_cast<bool>`),
 * so they work on any element type that has one. As with every overloaded
 * `&&` / `||`, both sides are always evaluated (no short circuit).
 * `& | ^` keep the element type and need the type to have them (`tensor<bool>`,
 * integers); a scalar operand is converted to `T`.
 */

namespace cognitive {
    template<typename T> requires properties::can_not<T>
    tensor<bool> operator!(const tensor<T>& a) {
        return detail::map_to<bool>(a, [](const T& x) { return static_cast<bool>(!x); });
    }

#define COGNITIVE_LOGIC_OPERATOR(SYMBOL)                                                           \
    template<typename T>                                                                           \
        requires properties::truthy<T>                                                             \
    tensor<bool> operator SYMBOL(const tensor<T>& a, const tensor<T>& b) {                         \
        return detail::broadcast_map<bool>(                                                        \
            a, b, [](const T& x, const T& y) { return static_cast<bool>(x) SYMBOL static_cast<bool>(y); }, \
            "operator" #SYMBOL);                                                                   \
    }                                                                                              \
    template<typename T, typename S>                                                               \
        requires (!properties::tensor_like<S> && properties::truthy<T> && properties::truthy<S>)   \
    tensor<bool> operator SYMBOL(const tensor<T>& a, const S& s) {                                 \
        const bool v = static_cast<bool>(s);                                                       \
        return detail::map_to<bool>(a, [v](const T& x) { return static_cast<bool>(x) SYMBOL v; }); \
    }                                                                                              \
    template<typename T, typename S>                                                               \
        requires (!properties::tensor_like<S> && properties::truthy<T> && properties::truthy<S>)   \
    tensor<bool> operator SYMBOL(const S& s, const tensor<T>& a) {                                 \
        const bool v = static_cast<bool>(s);                                                       \
        return detail::map_to<bool>(a, [v](const T& x) { return v SYMBOL static_cast<bool>(x); }); \
    }

    COGNITIVE_LOGIC_OPERATOR(&&)
    COGNITIVE_LOGIC_OPERATOR(||)
#undef COGNITIVE_LOGIC_OPERATOR

#define COGNITIVE_BITWISE_OPERATOR(SYMBOL, CONCEPT)                                                \
    template<typename T>                                                                           \
        requires properties::CONCEPT<T>                                                            \
    tensor<T> operator SYMBOL(const tensor<T>& a, const tensor<T>& b) {                            \
        return detail::broadcast_apply(a, b, [](const T& x, const T& y) { return x SYMBOL y; },    \
                                       "operator" #SYMBOL);                                        \
    }                                                                                              \
    template<typename T, typename S>                                                               \
        requires (!properties::tensor_like<S> && std::convertible_to<S, T> && properties::CONCEPT<T>) \
    tensor<T> operator SYMBOL(const tensor<T>& a, const S& s) {                                    \
        const T v = detail::scalar_to<T>(s, "operator" #SYMBOL);                                    \
        return detail::map_apply(a, [&v](const T& x) { return x SYMBOL v; });                      \
    }                                                                                              \
    template<typename T, typename S>                                                               \
        requires (!properties::tensor_like<S> && std::convertible_to<S, T> && properties::CONCEPT<T>) \
    tensor<T> operator SYMBOL(const S& s, const tensor<T>& a) {                                    \
        const T v = detail::scalar_to<T>(s, "operator" #SYMBOL);                                    \
        return detail::map_apply(a, [&v](const T& x) { return v SYMBOL x; });                      \
    }

    COGNITIVE_BITWISE_OPERATOR(&, can_bit_and)
    COGNITIVE_BITWISE_OPERATOR(|, can_bit_or)
    COGNITIVE_BITWISE_OPERATOR(^, can_bit_xor)
#undef COGNITIVE_BITWISE_OPERATOR

}
