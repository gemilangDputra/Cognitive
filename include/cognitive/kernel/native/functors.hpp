#pragma once

#include <concepts>
#include <limits>

#include <cognitive/backend/algorithms.hpp>
#include <cognitive/kernel/native/checked.hpp>
#include <cognitive/properties/numeric_traits.hpp>

/**
 * @file functors.hpp
 * @brief Named element-wise functors (instead of anonymous lambdas).
 *
 * A functor may carry a `static constexpr` identity (`alg`) that tells the
 * backend dispatcher which accelerator primitive computes the same thing
 * (oneDNN binary / eltwise). `eigen_op` does the same for Eigen. Anything
 * without them simply runs on the generic loop.
 *
 * An operation the core does not list (one that belongs to a module) brings its kernels itself instead: a member
 * `onednn(const float* in, float* out, n) -> bool` and / or `eigen(const T* in, T* out, n)`, plus a `name` for
 * the reports. The dispatchers call those members, so the core never has to know the operation. `commutative` lets the dispatcher swap operands when only the
 * first one needs broadcasting.
 *
 * `plus`, `minus`, `multiplies`, `divides` and `negate` go through `checked::` (kernel/native/checked.hpp): signed integer
 * overflow and integer division by zero are reported instead of being undefined behaviour. They carry
 * `checks_integers`, which tells the in-place kernels to verify an integer operation completely before they
 * write the first element (so a failing `a += b` leaves `a` unchanged).
 */

namespace cognitive::functor {
    template<class Op>
    concept has_binary_alg = requires { { Op::alg } -> std::convertible_to<backend::binary_alg>; };
    template<class Op>
    concept has_unary_alg = requires { { Op::alg } -> std::convertible_to<backend::unary_alg>; };

    /// The oneDNN primitive a binary functor corresponds to (`none` if it has no `alg`).
    template<class Op>
    constexpr backend::binary_alg binary_alg_of() noexcept {
        if constexpr (has_binary_alg<Op>) return Op::alg;
        else return backend::binary_alg::none;
    }

    /// The oneDNN primitive an element-wise unary functor corresponds to (`none` if it has no `alg`).
    template<class Op>
    constexpr backend::unary_alg unary_alg_of() noexcept {
        if constexpr (has_unary_alg<Op>) return Op::alg;
        else return backend::unary_alg::none;
    }

    template<class Op>
    concept has_eigen_binary = requires { { Op::eigen_op } -> std::convertible_to<backend::eigen_binary>; };
    template<class Op>
    concept has_eigen_unary = requires { { Op::eigen_op } -> std::convertible_to<backend::eigen_unary>; };

    /// The Eigen kernel a binary functor corresponds to (`none` if it has no `eigen_op`).
    template<class Op>
    constexpr backend::eigen_binary eigen_binary_of() noexcept {
        if constexpr (has_eigen_binary<Op>) return Op::eigen_op;
        else return backend::eigen_binary::none;
    }
    /// The Eigen kernel a unary functor corresponds to (`none` if it has no `eigen_op`).
    template<class Op>
    constexpr backend::eigen_unary eigen_unary_of() noexcept {
        if constexpr (has_eigen_unary<Op>) return Op::eigen_op;
        else return backend::eigen_unary::none;
    }

    /// A functor with its own oneDNN kernel (see the file comment).
    template<class Op>
    concept has_own_onednn = requires(const Op& op, const float* in, float* out, std::size_t n) {
        { op.onednn(in, out, n) } -> std::same_as<bool>;
    };
    /// A functor with its own Eigen kernel. It declares the member also in builds without Eigen.
    template<class Op>
    concept has_own_eigen = requires(const Op& op, const float* in, float* out, std::size_t n) { op.eigen(in, out, n); };

    /// The name of a unary operation in reports: the functor's `name`, else that of the core primitive.
    template<class Op, class Alg>
    constexpr const char* unary_name(Alg alg) noexcept {
        if constexpr (requires { { Op::name } -> std::convertible_to<const char*>; }) return Op::name;
        else return backend::to_string(alg);
    }

    struct plus {
        static constexpr backend::eigen_binary eigen_op = backend::eigen_binary::add;
        static constexpr backend::binary_alg alg = backend::binary_alg::add;
        static constexpr bool commutative = true;
        static constexpr bool checks_integers = true;
        template<class T> T operator()(const T& x, const T& y) const { return checked::add(x, y); }
    };
    struct minus {
        static constexpr backend::eigen_binary eigen_op = backend::eigen_binary::sub;
        static constexpr backend::binary_alg alg = backend::binary_alg::sub;
        static constexpr bool commutative = false;
        static constexpr bool checks_integers = true;
        template<class T> T operator()(const T& x, const T& y) const { return checked::sub(x, y); }
    };
    struct multiplies {
        static constexpr backend::eigen_binary eigen_op = backend::eigen_binary::mul;
        static constexpr backend::binary_alg alg = backend::binary_alg::mul;
        static constexpr bool commutative = true;
        static constexpr bool checks_integers = true;
        template<class T> T operator()(const T& x, const T& y) const { return checked::mul(x, y); }
    };
    struct divides {
        static constexpr backend::eigen_binary eigen_op = backend::eigen_binary::div;
        static constexpr backend::binary_alg alg = backend::binary_alg::div;
        static constexpr bool commutative = false;
        static constexpr bool checks_integers = true;
        template<class T> T operator()(const T& x, const T& y) const { return checked::div(x, y); }
    };

    /// Unary minus (`checked::neg`: `-INT_MIN` is an overflow error).
    struct negate {
        static constexpr bool checks_integers = true;
        template<class T> T operator()(const T& x) const { return checked::neg(x); }
    };

    /// True for the functors whose integer arithmetic can fail (see the file comment).
    template<class Op>
    concept checks_integer_arithmetic = requires { requires Op::checks_integers; };

    /// Larger of two (only `<` needed). Types with a quiet NaN propagate it, like numpy.
    struct maximum {
        static constexpr backend::eigen_binary eigen_op = backend::eigen_binary::max;
        static constexpr backend::binary_alg alg = backend::binary_alg::max;
        static constexpr bool commutative = true;
        template<class T> T operator()(const T& x, const T& y) const {
            if (properties::is_nan(x)) return x;
            if (properties::is_nan(y)) return y;
            return x < y ? y : x;
        }
    };
    /// Smaller of two (only `<` needed). Types with a quiet NaN propagate it, like numpy.
    struct minimum {
        static constexpr backend::eigen_binary eigen_op = backend::eigen_binary::min;
        static constexpr backend::binary_alg alg = backend::binary_alg::min;
        static constexpr bool commutative = true;
        template<class T> T operator()(const T& x, const T& y) const {
            if (properties::is_nan(x)) return x;
            if (properties::is_nan(y)) return y;
            return y < x ? y : x;
        }
    };

    /// `min(max(x, lo), hi)` with either bound optional; `lo > hi` gives `hi` (numpy `clip`).
    /// A NaN stays NaN. The bounds travel with the functor so Eigen can read them.
    template<class T, bool HasLo, bool HasHi>
    struct clamp_to {
        static constexpr backend::eigen_unary eigen_op =
            HasLo && HasHi ? backend::eigen_unary::clamp
                           : (HasLo ? backend::eigen_unary::clamp_min : backend::eigen_unary::clamp_max);
        T lo{}, hi{};
        T operator()(const T& x) const {
            T m = x;
            if constexpr (HasLo) { if (m < lo) m = lo; }
            if constexpr (HasHi) { if (hi < m) m = hi; }
            return m;
        }
    };
}
