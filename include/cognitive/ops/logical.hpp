#pragma once

#include <cognitive/core/scalar.hpp>
#include <cognitive/ops/elementwise.hpp>
#include <cognitive/ops/reduce_dim.hpp>
#include <cognitive/properties/is_can_compare.hpp>
#include <cognitive/properties/is_like_tensor.hpp>
#include <cognitive/shape/validate.hpp>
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

    // ---- all / any -----------------------------------------------------------
    template<typename T>
    bool tensor<T>::all() const requires properties::truthy<T> {
        if (size_ == 0) return true;
        const auto in = request_read();
        bool result = true;
        if (detail::is_flat(*this)) {
            const T* p = in.data() + geo_.offset;
            for (std::size_t i = 0; i < size_ && result; ++i) result = static_cast<bool>(p[i]);
        } else {
            detail::for_each_offset(geo_.shape, [&](std::size_t i) { result = result && static_cast<bool>(in.data()[i]); },
                                    detail::operand{&geo_.stride, geo_.offset});
        }
        return result;
    }

    template<typename T>
    bool tensor<T>::any() const requires properties::truthy<T> {
        if (size_ == 0) return false;
        const auto in = request_read();
        bool result = false;
        if (detail::is_flat(*this)) {
            const T* p = in.data() + geo_.offset;
            for (std::size_t i = 0; i < size_ && !result; ++i) result = static_cast<bool>(p[i]);
        } else {
            detail::for_each_offset(geo_.shape, [&](std::size_t i) { result = result || static_cast<bool>(in.data()[i]); },
                                    detail::operand{&geo_.stride, geo_.offset});
        }
        return result;
    }

    template<typename T>
    tensor<bool> tensor<T>::all(std::ptrdiff_t dim, bool keepdim) const requires properties::truthy<T> {
        const std::size_t d = shape::normalize_dim(dim, ndim(), "all()");
        return detail::reduce_dim<bool>(*this, d, keepdim, [](const T* p, std::size_t step, std::size_t n) {
            for (std::size_t k = 0; k < n; ++k, p += step) if (!static_cast<bool>(*p)) return false;
            return true;
        });
    }

    template<typename T>
    tensor<bool> tensor<T>::any(std::ptrdiff_t dim, bool keepdim) const requires properties::truthy<T> {
        const std::size_t d = shape::normalize_dim(dim, ndim(), "any()");
        return detail::reduce_dim<bool>(*this, d, keepdim, [](const T* p, std::size_t step, std::size_t n) {
            for (std::size_t k = 0; k < n; ++k, p += step) if (static_cast<bool>(*p)) return true;
            return false;
        });
    }
}
