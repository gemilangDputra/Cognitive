#pragma once

#include <concepts>
#include <optional>
#include <string_view>

#include <cognitive/kernel/blas/blas.hpp>
#include <cognitive/backend/dispatch.hpp>
#include <cognitive/kernel/onednn/onednn.hpp>
#include <cognitive/backend/selection.hpp>
#include <cognitive/backend/tags.hpp>
#include <cognitive/backend/eigen_dispatch.hpp>
#include <cognitive/kernel/native/elementwise.hpp>
#include <cognitive/kernel/native/functors.hpp>
#include <cognitive/tensor/paired_read.hpp>
#include <cognitive/geometry/broadcast.hpp>
#include <cognitive/tensor/declaration.hpp>

/**
 * @file elementwise_dispatch.hpp
 * @brief Backend-aware element-wise kernels: `binary_apply<B>` and `unary_apply<B>`.
 *
 * Elementwise.hpp holds the generic loops (any element type, any strides).
 * This header puts a backend in front of them:
 *
 *   automatic   oneDNN for large, packed `float` operands, else Eigen for large packed
 *               `float` / `double` ones (see
 *               `backend::onednn_min_elements`), otherwise the generic loop;
 *   onednn      oneDNN or an error; operands that are not packed row-major are
 *               copied into packed form first;
 *   blas        only `add` / `subtract` of equal-shaped operands (copy + axpy),
 *               everything else is an error: BLAS has no element-wise kernels;
 *   eigen       Eigen or an error: float / double, the operations in kernel/eigen/eigen.hpp
 *               (see backend/eigen_dispatch.hpp);
 *   native      the generic loop.
 */

namespace cognitive::detail {

#if COGNITIVE_HAS_ONEDNN
    template<bool Explicit, class T, class Op>
    std::optional<tensor<T>> onednn_binary(const tensor<T>& a, const tensor<T>& b, std::string_view where) {
        const shape_t out_shape = shape::broadcast_shapes(a.shape(), b.shape(), where);
        const std::size_t n = numel_unchecked(out_shape);
        if (n == 0) return std::nullopt;
        if constexpr (!Explicit) {
            if (n < backend::onednn_min_elements || !backend::onednn_enabled() || !is_flat(a) || !is_flat(b)) {
                return std::nullopt;
            }
        }
        const tensor<T> pa = packed(a), pb = packed(b);
        tensor<T> out = tensor<T>::empty(out_shape);
        bool ok = false;
        {
            const paired_read<T> in(pa, pb);
            auto write = out.request_write();
            ok = backend::binary(Op::alg, Op::commutative, in.a() + pa.offset(), pa.shape(), in.b() + pb.offset(),
                                 pb.shape(), write.data(), out_shape);
        }
        if (!ok) {
            if constexpr (Explicit) {
                backend::detail_dispatch::unsupported<backend::onednn>(where, backend::to_string(Op::alg),
                                                                       "oneDNN has no kernel for these shapes");
            } else {
                log::info<log::code::onednn_fallback>(where, backend::to_string(Op::alg), "these operand shapes");
                return std::nullopt;
            }
        }
        backend::note(backend::kind::onednn);
        return out;
    }
#endif

#if COGNITIVE_HAS_BLAS
    template<class T, class Op>
    std::optional<tensor<T>> blas_binary(const tensor<T>& a, const tensor<T>& b, std::string_view where) {
        constexpr bool add = Op::alg == backend::binary_alg::add, sub = Op::alg == backend::binary_alg::sub;
        if constexpr (!(add || sub)) {
            backend::detail_dispatch::unsupported<backend::blas>(where, backend::to_string(Op::alg),
                                                                 "BLAS has no such element-wise routine");
        } else {
            if (a.shape() != b.shape()) {
                backend::detail_dispatch::unsupported<backend::blas>(where, backend::to_string(Op::alg),
                                                                     "BLAS needs operands of equal shape (no broadcasting)");
            }
            if (a.size() == 0) return std::nullopt;
            const tensor<T> pa = packed(a), pb = packed(b);
            tensor<T> out = tensor<T>::empty(a.shape());
            {
                const paired_read<T> in(pa, pb);
                auto write = out.request_write();
                backend::copy(out.size(), in.a() + pa.offset(), write.data());
                backend::axpy(out.size(), T(add ? 1 : -1), in.b() + pb.offset(), write.data());
            }
            backend::note(backend::kind::blas);
            return out;
        }
        return std::nullopt;
    }
#endif

    /// The accelerated result of `op(a, b)`, or nullopt when the generic loop should run.
    template<backend::selector B, class T, class Op>
    std::optional<tensor<T>> accelerated_binary([[maybe_unused]] const tensor<T>& a, [[maybe_unused]] const tensor<T>& b,
                                           [[maybe_unused]] std::string_view where) {
        if constexpr (std::same_as<B, backend::native> || !functor::has_binary_alg<Op>) {
            return std::nullopt;
        } else if constexpr (std::same_as<B, backend::blas>) {
#if COGNITIVE_HAS_BLAS
            if constexpr (backend::blas_scalar<T>) return blas_binary<T, Op>(a, b, where);
            else backend::detail_dispatch::unsupported<B>(where, backend::to_string(Op::alg),
                                                          "the element type is not float or double");
#else
            backend::detail_dispatch::not_compiled<B>(where);
#endif
        } else if constexpr (std::same_as<B, backend::lapack>) {
            if constexpr (!config::has_lapack) backend::detail_dispatch::not_compiled<B>(where);
            else backend::detail_dispatch::unsupported<B>(where, backend::to_string(Op::alg), "LAPACK only has solve / inv / det / svd");
            return std::nullopt;
        } else if constexpr (std::same_as<B, backend::eigen>) {
            return eigen_binary_apply<true, T, Op>(a, b, where);
        } else {   // onednn or automatic
            constexpr bool explicit_onednn = std::same_as<B, backend::onednn>;
#if COGNITIVE_HAS_ONEDNN
            if constexpr (backend::onednn_scalar<T>) {
                auto r = onednn_binary<explicit_onednn, T, Op>(a, b, where);
                if (r || explicit_onednn) return r;
            } else if constexpr (explicit_onednn) {
                backend::detail_dispatch::unsupported<B>(where, backend::to_string(Op::alg),
                                                         "the element type is not float");
            }
#else
            if constexpr (explicit_onednn) backend::detail_dispatch::not_compiled<B>(where);
#endif
            if constexpr (!explicit_onednn) return eigen_binary_apply<false, T, Op>(a, b, where);   // automatic
            else return std::nullopt;
        }
    }

    /// `out = op(a, b)` after broadcasting, on backend `B`.
    template<backend::selector B = backend::automatic, typename T, typename Op>
    tensor<T> binary_apply(const tensor<T>& a, const tensor<T>& b, Op op, std::string_view where) {
        if (auto fast = accelerated_binary<B, T, Op>(a, b, where)) return std::move(*fast);
        backend::note(backend::kind::native);
        return broadcast_map<T>(a, b, std::move(op), where);
    }

    // ---- unary -------------------------------------------------------------

    /// `out = op(a)` on a backend. `alg`/`alpha`/`beta` name the oneDNN primitive that does the same.
    template<backend::selector B = backend::automatic, typename T, typename Op>
    tensor<T> unary_apply(const tensor<T>& a, Op op, backend::unary_alg alg, std::string_view where,
                          [[maybe_unused]] float alpha = 0, [[maybe_unused]] float beta = 0) {
        if constexpr (std::same_as<B, backend::blas>) {
            if constexpr (!config::has_blas) backend::detail_dispatch::not_compiled<B>(where);
            else backend::detail_dispatch::unsupported<B>(where, functor::unary_name<Op>(alg),
                                                          "BLAS has no element-wise routine for it");
        } else if constexpr (std::same_as<B, backend::native>) {
            backend::note(backend::kind::native);
            return map_apply(a, std::move(op));
        } else if constexpr (std::same_as<B, backend::lapack>) {
            if constexpr (!config::has_lapack) backend::detail_dispatch::not_compiled<B>(where);
            else backend::detail_dispatch::unsupported<B>(where, functor::unary_name<Op>(alg), "LAPACK only has solve / inv / det / svd");
        } else if constexpr (std::same_as<B, backend::eigen>) {
            if (auto fast = eigen_unary_apply<true, T, Op>(a, op, where)) return std::move(*fast);
            backend::note(backend::kind::native);   // an empty tensor
            return map_apply(a, std::move(op));
        } else {   // onednn or automatic
            constexpr bool explicit_onednn = std::same_as<B, backend::onednn>;
#if COGNITIVE_HAS_ONEDNN
            if constexpr (backend::onednn_scalar<T>) {
                const std::size_t n = a.size();
                const bool eligible = (alg != backend::unary_alg::none || functor::has_own_onednn<Op>) && n > 0 &&
                    (explicit_onednn || (backend::onednn_enabled() && n >= backend::onednn_min_elements && is_flat(a)));
                if (eligible) {
                    const tensor<T> pa = packed(a);
                    tensor<T> out = tensor<T>::empty(a.shape());
                    bool ok = false;
                    {
                        const auto in = pa.request_read();
                        auto write = out.request_write();
                        if constexpr (functor::has_own_onednn<Op>) ok = op.onednn(in.data() + pa.offset(), write.data(), n);
                        else ok = backend::eltwise(alg, in.data() + pa.offset(), write.data(), n, alpha, beta);
                    }
                    if (ok) { backend::note(backend::kind::onednn); return out; }
                    if constexpr (explicit_onednn) {
                        backend::detail_dispatch::unsupported<B>(where, functor::unary_name<Op>(alg),
                                                                 "oneDNN has no kernel for it");
                    } else {
                        log::info<log::code::onednn_fallback>(where, functor::unary_name<Op>(alg), "this tensor");
                    }
                }
            } else if constexpr (explicit_onednn) {
                backend::detail_dispatch::unsupported<B>(where, functor::unary_name<Op>(alg), "the element type is not float");
            }
#else
            if constexpr (explicit_onednn) backend::detail_dispatch::not_compiled<B>(where);
#endif
            if constexpr (!explicit_onednn) {   // automatic
                if (auto fast = eigen_unary_apply<false, T, Op>(a, op, where)) return std::move(*fast);
            }
            backend::note(backend::kind::native);
            return map_apply(a, std::move(op));
        }
    }

    /// `g * x` inside a backward function, on the backend of the forward call. A named backend gets `g`
    /// packed first: `g` may be an expanded (stride 0) view, as `sum()` hands one out.
    template<backend::selector B, typename T>
    tensor<T> gradient_product(const tensor<T>& g, const tensor<T>& x) {
        if constexpr (std::same_as<B, backend::automatic>) {
            return binary_apply<B>(g, x, functor::multiplies{}, "backward()");
        } else {
            return binary_apply<B>(packed(g), x, functor::multiplies{}, "backward()");
        }
    }

    /// `g / x` inside a backward function, the same way as `gradient_product`.
    template<backend::selector B, typename T>
    tensor<T> gradient_quotient(const tensor<T>& g, const tensor<T>& x) {
        if constexpr (std::same_as<B, backend::automatic>) {
            return binary_apply<B>(g, x, functor::divides{}, "backward()");
        } else {
            return binary_apply<B>(packed(g), x, functor::divides{}, "backward()");
        }
    }
}
