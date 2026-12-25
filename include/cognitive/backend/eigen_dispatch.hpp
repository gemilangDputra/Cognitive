#pragma once

#include <cstddef>
#include <optional>
#include <string_view>

#include <cognitive/backend/dispatch.hpp>
#include <cognitive/kernel/eigen/eigen.hpp>
#include <cognitive/backend/selection.hpp>
#include <cognitive/backend/tags.hpp>
#include <cognitive/kernel/native/elementwise.hpp>
#include <cognitive/kernel/native/functors.hpp>
#include <cognitive/tensor/paired_read.hpp>
#include <cognitive/geometry/broadcast.hpp>
#include <cognitive/tensor/declaration.hpp>

/**
 * @file eigen_dispatch.hpp
 * @brief Runs an element-wise functor on Eigen, for the tensor-level dispatchers.
 *
 * `eigen_binary_apply` / `eigen_unary_apply` return the result, or `nullopt`
 * when the generic loop should run. Two rules decide which:
 *
 *   explicit (`Explicit` = true, `backend::eigen`)
 *     Eigen or an error: not compiled in, an element type other than float or
 *     double, or an operation Eigen has no kernel for (`trunc`) is reported.
 *     Operands that are not packed row-major are copied into packed form, and
 *     broadcast ones are expanded first. An empty result returns `nullopt`.
 *   automatic (`Explicit` = false)
 *     Eigen only when it wins without a hidden copy: at least
 *     `backend::eigen_min_elements` elements, `enable_eigen(true)`, and every
 *     operand either a single value or a packed run of the full output shape.
 *     Anything else, or anything Eigen cannot do, is `nullopt` (never an error).
 *
 * The functor names its Eigen kernel in `eigen_op`, or brings its own `eigen()` member (see kernel/native/functors.hpp).
 */

namespace cognitive::detail {
    /// `a Op b` (broadcast) on Eigen; `Op` carries `eigen_op` of type `backend::eigen_binary`.
    template<bool Explicit, class T, class Op>
    std::optional<tensor<T>> eigen_binary_apply(const tensor<T>& a, const tensor<T>& b, std::string_view where) {
        constexpr backend::eigen_binary K = functor::eigen_binary_of<Op>();
        if constexpr (K == backend::eigen_binary::none) {
            if constexpr (Explicit) {
                backend::detail_dispatch::unsupported<backend::eigen>(where, "this operation", "Eigen has no kernel for it");
            }
            return std::nullopt;
        } else if constexpr (!config::has_eigen) {
            if constexpr (Explicit) backend::detail_dispatch::not_compiled<backend::eigen>(where);
            return std::nullopt;
        } else if constexpr (!backend::eigen_scalar<T>) {
            if constexpr (Explicit) {
                backend::detail_dispatch::unsupported<backend::eigen>(where, backend::to_string(K),
                                                                      "the element type is not float or double");
            }
            return std::nullopt;
        } else {
#if COGNITIVE_HAS_EIGEN
            const shape_t out_shape = shape::broadcast_shapes(a.shape(), b.shape(), where);
            const std::size_t n = numel_unchecked(out_shape);
            if (n == 0) return std::nullopt;
            if constexpr (!Explicit) {
                const auto direct = [&](const tensor<T>& x) {
                    return x.size() == 1 || (x.shape() == out_shape && is_flat(x));
                };
                if (n < backend::eigen_min_elements || !backend::eigen_enabled() || !direct(a) || !direct(b)) {
                    return std::nullopt;
                }
            }

            // A one-element operand is read as a number; the other one is a packed run of n elements,
            // expanded to the output shape first when it is broadcast.
            const bool b_is_number = b.size() == 1;
            const bool a_is_number = !b_is_number && a.size() == 1;
            const auto as_run = [&](const tensor<T>& x) {
                return x.shape() == out_shape ? packed(x) : packed(x.detach().expand(out_shape));
            };
            const tensor<T> pa = a_is_number ? packed(a) : as_run(a);
            const tensor<T> pb = b_is_number ? packed(b) : as_run(b);

            tensor<T> out = tensor<T>::empty(out_shape);
            {
                const paired_read<T> in(pa, pb);
                auto write = out.request_write();
                backend::binary<K>(in.a() + pa.offset(), a_is_number, in.b() + pb.offset(), b_is_number,
                                   write.data(), n);
            }
            backend::note(backend::kind::eigen);
            return out;
#else
            return std::nullopt;
#endif
        }
    }

    /// `op(a)` on Eigen; `Op` carries `eigen_op` of type `backend::eigen_unary` (and `lo` / `hi` for the clamps).
    template<bool Explicit, class T, class Op>
    std::optional<tensor<T>> eigen_unary_apply(const tensor<T>& a, const Op& op, std::string_view where) {
        constexpr backend::eigen_unary K = functor::eigen_unary_of<Op>();
        if constexpr (!functor::has_own_eigen<Op> && !backend::eigen_supported(K)) {
            if constexpr (Explicit) {
                backend::detail_dispatch::unsupported<backend::eigen>(where, functor::unary_name<Op>(K),
                                                                      "Eigen has no kernel for it");
            }
            return std::nullopt;
        } else if constexpr (!config::has_eigen) {
            if constexpr (Explicit) backend::detail_dispatch::not_compiled<backend::eigen>(where);
            return std::nullopt;
        } else if constexpr (!backend::eigen_scalar<T>) {
            if constexpr (Explicit) {
                backend::detail_dispatch::unsupported<backend::eigen>(where, functor::unary_name<Op>(K),
                                                                      "the element type is not float or double");
            }
            return std::nullopt;
        } else {
#if COGNITIVE_HAS_EIGEN
            const std::size_t n = a.size();
            if (n == 0) return std::nullopt;
            if constexpr (!Explicit) {
                if (n < backend::eigen_min_elements || !backend::eigen_enabled() || !is_flat(a)) return std::nullopt;
            }
            const tensor<T> pa = packed(a);
            tensor<T> out = tensor<T>::empty(a.shape());
            {
                const auto in = pa.request_read();
                auto write = out.request_write();
                if constexpr (functor::has_own_eigen<Op>) op.eigen(in.data() + pa.offset(), write.data(), n);
                else backend::unary<K>(in.data() + pa.offset(), write.data(), n, op);
            }
            backend::note(backend::kind::eigen);
            return out;
#else
            return std::nullopt;
#endif
        }
    }
}
