#pragma once

#include <cmath>
#include <type_traits>
#include <cognitive/backend/tags.hpp>
#include <cognitive/kernel/native/unary_math.hpp>

/**
 * @file trig.hpp
 * @brief Element functors of ops/trig.hpp.
 */

namespace cognitive::functor {
#define COGNITIVE_STD_FUNCTOR(NAME)                                                                \
    struct NAME {                                                                                  \
        static constexpr backend::eigen_unary eigen_op = backend::eigen_unary::NAME;               \
        template<class T> T operator()(const T& x) const {                                         \
            if constexpr (std::is_floating_point_v<T>) return static_cast<T>(std::NAME(x));        \
            else return static_cast<T>(std::NAME(static_cast<long double>(x)));                    \
        }                                                                                          \
    };
    COGNITIVE_STD_FUNCTOR(sin)
    COGNITIVE_STD_FUNCTOR(cos)
    COGNITIVE_STD_FUNCTOR(tan)
    COGNITIVE_STD_FUNCTOR(asin)
    COGNITIVE_STD_FUNCTOR(acos)
    COGNITIVE_STD_FUNCTOR(atan)
    COGNITIVE_STD_FUNCTOR(sinh)
    COGNITIVE_STD_FUNCTOR(cosh)
    COGNITIVE_STD_FUNCTOR(tanh)
    COGNITIVE_STD_FUNCTOR(asinh)
    COGNITIVE_STD_FUNCTOR(acosh)
    COGNITIVE_STD_FUNCTOR(atanh)
#undef COGNITIVE_STD_FUNCTOR
}
