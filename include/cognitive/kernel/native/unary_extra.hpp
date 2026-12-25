#pragma once

#include <cmath>
#include <type_traits>
#include <cognitive/backend/tags.hpp>
#include <cognitive/kernel/native/unary_math.hpp>
#include <cognitive/kernel/native/functors.hpp>
#include <cognitive/properties/numeric_traits.hpp>

/**
 * @file unary_extra.hpp
 * @brief Element functors of ops/unary_extra.hpp.
 */

namespace cognitive::functor {
    namespace detail_extra {
        /// `f(x)` in `T` for the built-in floating types, in `long double` for any other fractional type.
        template<class T, class F>
        T apply(const T& x, F f) {
            if constexpr (std::is_floating_point_v<T>) return static_cast<T>(f(x));
            else return static_cast<T>(f(static_cast<long double>(x)));
        }
    }

#define COGNITIVE_STD_FUNCTOR(NAME)                                                                \
    struct NAME {                                                                                  \
        static constexpr backend::eigen_unary eigen_op = backend::eigen_unary::NAME;               \
        template<class T> T operator()(const T& x) const {                                         \
            return detail_extra::apply(x, [](const auto& v) { return std::NAME(v); });             \
        }                                                                                          \
    };
    COGNITIVE_STD_FUNCTOR(cbrt)
    COGNITIVE_STD_FUNCTOR(log2)
    COGNITIVE_STD_FUNCTOR(log10)
    COGNITIVE_STD_FUNCTOR(exp2)
#undef COGNITIVE_STD_FUNCTOR

    struct rsqrt {
        static constexpr backend::eigen_unary eigen_op = backend::eigen_unary::rsqrt;
        template<class T> T operator()(const T& x) const {
            return detail_extra::apply(x, [](const auto& v) { return std::remove_cvref_t<decltype(v)>{1} / std::sqrt(v); });
        }
    };
    struct reciprocal {
        static constexpr backend::eigen_unary eigen_op = backend::eigen_unary::reciprocal;
        template<class T> T operator()(const T& x) const {
            return detail_extra::apply(x, [](const auto& v) { return std::remove_cvref_t<decltype(v)>{1} / v; });
        }
    };
    struct sigmoid {
        static constexpr backend::eigen_unary eigen_op = backend::eigen_unary::sigmoid;
        static constexpr backend::unary_alg alg = backend::unary_alg::logistic;
        template<class T> T operator()(const T& x) const {
            return detail_extra::apply(x, [](const auto& v) {
                using F = std::remove_cvref_t<decltype(v)>;
                if (v >= F{0}) return F{1} / (F{1} + std::exp(-v));
                const F e = std::exp(v);                                   // never overflows; NaN stays NaN
                return e / (F{1} + e);
            });
        }
    };
}
