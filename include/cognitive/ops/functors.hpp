#pragma once

#include <concepts>
#include <limits>

#include <cognitive/backend/algorithms.hpp>

/**
 * @file functors.hpp
 * @brief Named element-wise functors (instead of anonymous lambdas).
 *
 * A functor may carry a `static constexpr` identity (`alg`) that tells the
 * backend dispatcher which accelerator primitive computes the same thing
 * (oneDNN binary / eltwise). Anything without an `alg` simply runs on the
 * generic loop. `commutative` lets the dispatcher swap operands when only the
 * first one needs broadcasting.
 */

namespace cognitive::functor {
    template<class Op>
    concept has_binary_alg = requires { { Op::alg } -> std::convertible_to<backend::binary_alg>; };
    template<class Op>
    concept has_unary_alg = requires { { Op::alg } -> std::convertible_to<backend::unary_alg>; };

    /// The oneDNN primitive an element-wise unary functor corresponds to (`none` if it has no `alg`).
    template<class Op>
    constexpr backend::unary_alg unary_alg_of() noexcept {
        if constexpr (has_unary_alg<Op>) return Op::alg;
        else return backend::unary_alg::none;
    }

    struct plus {
        static constexpr backend::binary_alg alg = backend::binary_alg::add;
        static constexpr bool commutative = true;
        template<class T> auto operator()(const T& x, const T& y) const { return x + y; }
    };
    struct minus {
        static constexpr backend::binary_alg alg = backend::binary_alg::sub;
        static constexpr bool commutative = false;
        template<class T> auto operator()(const T& x, const T& y) const { return x - y; }
    };
    struct multiplies {
        static constexpr backend::binary_alg alg = backend::binary_alg::mul;
        static constexpr bool commutative = true;
        template<class T> auto operator()(const T& x, const T& y) const { return x * y; }
    };
    struct divides {
        static constexpr backend::binary_alg alg = backend::binary_alg::div;
        static constexpr bool commutative = false;
        template<class T> auto operator()(const T& x, const T& y) const { return x / y; }
    };

    /// Larger of two (only `<` needed). Types with a quiet NaN propagate it, like numpy.
    struct maximum {
        static constexpr backend::binary_alg alg = backend::binary_alg::max;
        static constexpr bool commutative = true;
        template<class T> T operator()(const T& x, const T& y) const {
            if constexpr (std::numeric_limits<T>::has_quiet_NaN) {
                if (x != x) return x;
                if (y != y) return y;
            }
            return x < y ? y : x;
        }
    };
    /// Smaller of two (only `<` needed). Types with a quiet NaN propagate it, like numpy.
    struct minimum {
        static constexpr backend::binary_alg alg = backend::binary_alg::min;
        static constexpr bool commutative = true;
        template<class T> T operator()(const T& x, const T& y) const {
            if constexpr (std::numeric_limits<T>::has_quiet_NaN) {
                if (x != x) return x;
                if (y != y) return y;
            }
            return y < x ? y : x;
        }
    };
}
