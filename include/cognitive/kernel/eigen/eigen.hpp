#pragma once

#include <concepts>
#include <cstddef>

#include <cognitive/backend/algorithms.hpp>
#include <cognitive/backend/selection.hpp>
#include <cognitive/geometry/iterate.hpp>
#include <cognitive/geometry/matmul_plan.hpp>

#if COGNITIVE_HAS_EIGEN
#include <Eigen/Core>
#endif

/**
 * @file eigen.hpp
 * @brief The Eigen backend (`float` and `double`): vectorised element-wise
 *        kernels and matrix products.
 *
 * Only compiled when `COGNITIVE_HAS_EIGEN` is set. Everything works on packed
 * runs of `n` elements (Eigen `Map`s, nothing is copied), so the caller hands
 * the kernels flat memory; broadcasting is the caller's business.
 *
 *   binary<K>(a, a_is_number, b, b_is_number, out, n)
 *       out[i] = a[i] `K` b[i]; an operand flagged as a number is one value
 *       (read from its first element) used for every i. add, subtract,
 *       multiply, divide, maximum, minimum, pow. `maximum` / `minimum`
 *       propagate NaN like the generic loop.
 *   unary<K>(in, out, n, op)
 *       abs, square, sqrt, exp, log, floor, ceil, round (half to even), sign,
 *       sin, cos, tan, asin, acos, atan, sinh, cosh, tanh, asinh, acosh, atanh,
 *       rsqrt, reciprocal, sigmoid, log2, log10, relu,
 *       clamp / clamp_min / clamp_max (the bounds are `op.lo` / `op.hi`).
 *       There is no kernel for `trunc`, `cbrt` and `exp2` (Eigen 3.4 has none), see `eigen_supported`.
 *   eigen_matmul(plan, a, b, out)
 *       the batched product of geometry/matmul_plan.hpp, strided operands included.
 *
 * `out` may be the same run as an input (element i reads and writes i only).
 */

namespace cognitive::backend {
    template<class T>
    concept eigen_scalar = std::same_as<T, float> || std::same_as<T, double>;

#if COGNITIVE_HAS_EIGEN
    namespace detail_eigen {
        /// A condition that depends on a template argument but is always false (for `static_assert`).
        template<auto> inline constexpr bool always_false = false;

        template<class T> using array_t   = Eigen::Array<T, Eigen::Dynamic, 1>;
        template<class T> using in_array  = Eigen::Map<const array_t<T>>;
        template<class T> using out_array = Eigen::Map<array_t<T>>;

        inline Eigen::Index count(std::size_t n) noexcept { return static_cast<Eigen::Index>(n); }

        /// `out = x K y`, assigned here so every temporary of the expression lives long enough.
        template<eigen_binary K, class Out, class X, class Y>
        void assign(Out& out, const X& x, const Y& y) {
            if constexpr (K == eigen_binary::add)      out = x + y;
            else if constexpr (K == eigen_binary::sub) out = x - y;
            else if constexpr (K == eigen_binary::mul) out = x * y;
            else if constexpr (K == eigen_binary::div) out = x / y;
            else if constexpr (K == eigen_binary::max) out = (x != x).select(x, (y != y).select(y, x.max(y)));
            else if constexpr (K == eigen_binary::min) out = (x != x).select(x, (y != y).select(y, x.min(y)));
            else if constexpr (K == eigen_binary::pow) out = x.pow(y);
            else static_assert(always_false<K>, "no Eigen kernel for this operation");
        }
    }

    template<eigen_binary K, eigen_scalar T>
    void binary(const T* a, bool a_is_number, const T* b, bool b_is_number, T* out, std::size_t n) {
        using namespace detail_eigen;
        out_array<T> o(out, count(n));
        if (b_is_number)      assign<K>(o, in_array<T>(a, count(n)), array_t<T>::Constant(count(n), *b));
        else if (a_is_number) assign<K>(o, array_t<T>::Constant(count(n), *a), in_array<T>(b, count(n)));
        else                  assign<K>(o, in_array<T>(a, count(n)), in_array<T>(b, count(n)));
    }

    template<eigen_unary K, eigen_scalar T, class Op>
    void unary(const T* in, T* out, std::size_t n, const Op& op) {
        using namespace detail_eigen;
        in_array<T> x(in, count(n));
        out_array<T> o(out, count(n));
        if constexpr (K == eigen_unary::abs)         o = x.abs();
        else if constexpr (K == eigen_unary::square) o = x.square();
        else if constexpr (K == eigen_unary::sqrt)   o = x.sqrt();
        else if constexpr (K == eigen_unary::exp)    o = x.exp();
        else if constexpr (K == eigen_unary::log)    o = x.log();
        else if constexpr (K == eigen_unary::floor)  o = x.floor();
        else if constexpr (K == eigen_unary::ceil)   o = x.ceil();
        else if constexpr (K == eigen_unary::round)  o = x.rint();     // half to even, like std::nearbyint
        else if constexpr (K == eigen_unary::sign)   o = x.sign();
        else if constexpr (K == eigen_unary::sin) o = x.sin();
        else if constexpr (K == eigen_unary::cos) o = x.cos();
        else if constexpr (K == eigen_unary::tan) o = x.tan();
        else if constexpr (K == eigen_unary::asin) o = x.asin();
        else if constexpr (K == eigen_unary::acos) o = x.acos();
        else if constexpr (K == eigen_unary::atan) o = x.atan();
        else if constexpr (K == eigen_unary::sinh) o = x.sinh();
        else if constexpr (K == eigen_unary::cosh) o = x.cosh();
        else if constexpr (K == eigen_unary::tanh) o = x.tanh();
        else if constexpr (K == eigen_unary::asinh) o = x.asinh();
        else if constexpr (K == eigen_unary::acosh) o = x.acosh();
        else if constexpr (K == eigen_unary::atanh) o = x.atanh();
        else if constexpr (K == eigen_unary::rsqrt) o = x.rsqrt();
        else if constexpr (K == eigen_unary::reciprocal) o = x.inverse();
        else if constexpr (K == eigen_unary::sigmoid) o = x.logistic();
        else if constexpr (K == eigen_unary::log2) o = x.log2();
        else if constexpr (K == eigen_unary::log10) o = x.log10();
        else if constexpr (K == eigen_unary::relu)      o = (x != x).select(x, x.max(T{}));
        else if constexpr (K == eigen_unary::clamp)     o = (x != x).select(x, x.max(op.lo).min(op.hi));
        else if constexpr (K == eigen_unary::clamp_min) o = (x != x).select(x, x.max(op.lo));
        else if constexpr (K == eigen_unary::clamp_max) o = (x != x).select(x, x.min(op.hi));
        else static_assert(always_false<K>, "no Eigen kernel for this operation");
    }

    /**
     * Batched matrix product `out = a . b` for a plan from `detail::make_matmul_plan`.
     * The pointers are the first element of each operand; `out` is row-major packed.
     * @return false (and does nothing) for an empty matrix, which the native kernel writes.
     */
    template<eigen_scalar T>
    bool eigen_matmul(const detail::matmul_plan& p, const T* a, const T* b, T* out) {
        if (p.M == 0 || p.N == 0 || p.K == 0) return false;
        using namespace detail_eigen;
        using matrix = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
        using stride = Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>;   // (outer = row step, inner = column step)
        const Eigen::Index M = count(p.M), N = count(p.N), K = count(p.K);
        detail::for_each_offset(p.batch,
            [&](std::size_t ba, std::size_t bb, std::size_t bo) {
                Eigen::Map<const matrix, Eigen::Unaligned, stride> A(a + ba, M, K, stride(count(p.a_row), count(p.a_col)));
                Eigen::Map<const matrix, Eigen::Unaligned, stride> B(b + bb, K, N, stride(count(p.b_row), count(p.b_col)));
                Eigen::Map<matrix> C(out + bo, M, N);
                C.noalias() = A * B;
            },
            detail::operand{&p.a_batch_stride, 0}, detail::operand{&p.b_batch_stride, 0},
            detail::operand{&p.out_batch_stride, 0});
        return true;
    }
#endif
}
