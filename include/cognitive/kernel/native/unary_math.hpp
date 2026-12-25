#pragma once

#include <array>
#include <cmath>
#include <limits>
#include <string_view>
#include <type_traits>
#include <cognitive/backend/tags.hpp>
#include <cognitive/kernel/native/functors.hpp>
#include <cognitive/properties/numeric_traits.hpp>

/**
 * @file unary_math.hpp
 * @brief Element functors of ops/unary_math.hpp.
 */

namespace cognitive::functor {
    struct abs {
        static constexpr backend::eigen_unary eigen_op = backend::eigen_unary::abs;
        static constexpr backend::unary_alg alg = backend::unary_alg::abs;
        static constexpr bool checks_integers = true;
        template<class T> T operator()(const T& x) const {
            if constexpr (std::is_floating_point_v<T>) return static_cast<T>(std::fabs(x));
            else if constexpr (std::is_unsigned_v<T>) return x;
            else return x < T{} ? checked::neg(x, "abs()") : x;   // abs(INT_MIN) is an overflow error
        }
    };
    struct sign {
        static constexpr backend::eigen_unary eigen_op = backend::eigen_unary::sign;
        template<class T> T operator()(const T& x) const {
            if (properties::is_nan(x)) return x;
            if constexpr (std::is_unsigned_v<T>) return T{} < x ? T{1} : T{};
            else return x < T{} ? static_cast<T>(-T{1}) : (T{} < x ? T{1} : T{});
        }
    };
    struct square {
        static constexpr backend::eigen_unary eigen_op = backend::eigen_unary::square;
        static constexpr backend::unary_alg alg = backend::unary_alg::square;
        static constexpr bool checks_integers = true;
        template<class T> T operator()(const T& x) const { return checked::mul(x, x, "square()"); }
    };

#define COGNITIVE_FLOAT_FUNCTOR(NAME, STD_FN, ALG)                                                 \
    struct NAME {                                                                                  \
        static constexpr backend::eigen_unary eigen_op = backend::eigen_unary::NAME;               \
        static constexpr backend::unary_alg alg = backend::unary_alg::ALG;                         \
        template<class T> T operator()(const T& x) const {                                         \
            if constexpr (std::is_floating_point_v<T>) return static_cast<T>(std::STD_FN(x));      \
            else return static_cast<T>(std::STD_FN(static_cast<long double>(x)));                  \
        }                                                                                          \
    };
    COGNITIVE_FLOAT_FUNCTOR(sqrt,  sqrt,      sqrt)
    COGNITIVE_FLOAT_FUNCTOR(exp,   exp,       exp)
    COGNITIVE_FLOAT_FUNCTOR(log,   log,       log)
    COGNITIVE_FLOAT_FUNCTOR(floor, floor,     none)
    COGNITIVE_FLOAT_FUNCTOR(ceil,  ceil,      none)
    COGNITIVE_FLOAT_FUNCTOR(trunc, trunc,     none)
    COGNITIVE_FLOAT_FUNCTOR(round, nearbyint, none)   // half to even, like numpy
#undef COGNITIVE_FLOAT_FUNCTOR
}
