#pragma once

#include <string_view>

#include <cognitive/autograd/mode.hpp>
#include <cognitive/kernel/blas/blas.hpp>
#include <cognitive/kernel/eigen/eigen.hpp>
#include <cognitive/kernel/onednn/onednn.hpp>
#include <cognitive/backend/selection.hpp>
#include <cognitive/geometry/iterate.hpp>
#include <cognitive/log/report.hpp>
#include <cognitive/kernel/native/functors.hpp>
#include <cognitive/ops/inplace.hpp>
#include <cognitive/ops/power.hpp>
#include <cognitive/ops/trig.hpp>
#include <cognitive/ops/unary_extra.hpp>
#include <cognitive/ops/unary_math.hpp>
#include <cognitive/properties/is_contiguous.hpp>
#include <cognitive/tensor/core.hpp>

/**
 * @file inplace_math.hpp
 * @brief `neg_ abs_ sign_ square_ sqrt_ exp_ log_ floor_ ceil_ trunc_ round_ clamp_ clamp_min_ clamp_max_
 *        maximum_ minimum_ pow_`: the element-wise math functions writing into the tensor itself.
 *
 * Same contract as `+=`: the result is written through every handle on the storage,
 * nothing is recorded for autograd (a tensor that requires grad is an
 * error), a const view is an error, and a stride-0 (broadcast) target is warned about.
 *
 * Backends, when the target is one packed row-major run: BLAS `scal` for `neg_`
 * (float, double); oneDNN eltwise for abs / square / sqrt / exp / log / clamp on large
 * `float` tensors (source and destination may be the same memory); Eigen for abs / sign /
 * square / sqrt / exp / log / floor / ceil / round / the clamps on large `float` / `double`
 * tensors (not `trunc`, not `neg_`).
 */

namespace cognitive::detail {
    /// Runs a module's own unary functor in place, with the same checks and backends as the core's `_()` functions.
    struct inplace_access {
        template<class T, class Op>
        static void unary(tensor<T>& t, Op op, std::string_view where) {
            t.apply_unary_inplace(op, functor::unary_alg_of<Op>(), where);
        }
    };
}

namespace cognitive {
    template<typename T>
    template<class Op>
    void tensor<T>::apply_unary_inplace(Op op, backend::unary_alg alg, std::string_view where, float alpha, float beta) {
        require_storage(where);
        require_in_place(where);
        warn_if_broadcast(where);
        if (size_ == 0) return;

        auto out = data_->request_write();
        T* po = out.data();
        const bool packed = layout_ == cognitive::layout::row_major && properties::is_contiguous(*this);

#if COGNITIVE_HAS_ONEDNN
        if constexpr (backend::onednn_scalar<T>) {
            if (packed && (alg != backend::unary_alg::none || functor::has_own_onednn<Op>) && backend::onednn_enabled() &&
                size_ >= backend::onednn_min_elements) {
                T* p = po + geo_.offset;
                bool ok = false;
                if constexpr (functor::has_own_onednn<Op>) ok = op.onednn(p, p, size_);
                else ok = backend::eltwise(alg, p, p, size_, alpha, beta);
                if (ok) {
                    backend::note(backend::kind::onednn);
                    return;
                }
            }
        }
#else
        (void)alpha; (void)beta; (void)alg;
#endif
#if COGNITIVE_HAS_EIGEN
        if constexpr (backend::eigen_scalar<T>) {
            constexpr backend::eigen_unary kind = functor::eigen_unary_of<Op>();
            if constexpr (functor::has_own_eigen<Op> || backend::eigen_supported(kind)) {
                if (packed && backend::eigen_enabled() && size_ >= backend::eigen_min_elements) {
                    T* p = po + geo_.offset;
                    if constexpr (functor::has_own_eigen<Op>) op.eigen(p, p, size_);
                    else backend::unary<kind>(p, p, size_, op);
                    backend::note(backend::kind::eigen);
                    return;
                }
            }
        }
#endif
        (void)packed;
        backend::note(backend::kind::native);
        if constexpr (functor::checks_integer_arithmetic<Op> && std::is_integral_v<T>) {
            // `abs_` / `square_` / `neg_` of an integer can overflow: verify everything before writing anything.
            detail::for_each_offset(geo_.shape, [&](std::size_t i) { (void)op(po[i]); },
                                    detail::operand{&geo_.stride, geo_.offset});
        }
        detail::for_each_offset(geo_.shape, [&](std::size_t i) { po[i] = static_cast<T>(op(po[i])); },
                                detail::operand{&geo_.stride, geo_.offset});
    }

    template<typename T>
    tensor<T>& tensor<T>::neg_() requires properties::can_neg<T> {
        require_storage("neg_()");
        require_in_place("neg_()");
#if COGNITIVE_HAS_BLAS
        if constexpr (backend::blas_scalar<T>) {
            if (backend::blas_enabled() && size_ > 0 && layout_ == cognitive::layout::row_major &&
                properties::is_contiguous(*this)) {
                auto out = data_->request_write();
                if (backend::scal(size_, static_cast<T>(-1), out.data() + geo_.offset)) {
                    backend::note(backend::kind::blas);
                    return *this;
                }
            }
        }
#endif
        apply_unary_inplace(functor::negate{}, backend::unary_alg::none, "neg_()");
        return *this;
    }

#define COGNITIVE_INPLACE_UNARY(NAME, CONCEPT, FUNCTOR)                                                       \
    template<typename T>                                                                                      \
    tensor<T>& tensor<T>::NAME##_() requires properties::CONCEPT<T> {                                         \
        apply_unary_inplace(functor::FUNCTOR{}, functor::unary_alg_of<functor::FUNCTOR>(), #NAME "_()");       \
        return *this;                                                                                         \
    }
    COGNITIVE_INPLACE_UNARY(abs,    can_abs,        abs)
    COGNITIVE_INPLACE_UNARY(sign,   can_sign,       sign)
    COGNITIVE_INPLACE_UNARY(square, can_square,     square)
    COGNITIVE_INPLACE_UNARY(sqrt,   can_float_math, sqrt)
    COGNITIVE_INPLACE_UNARY(exp,    can_float_math, exp)
    COGNITIVE_INPLACE_UNARY(log,    can_float_math, log)
    COGNITIVE_INPLACE_UNARY(floor,  can_float_math, floor)
    COGNITIVE_INPLACE_UNARY(ceil,   can_float_math, ceil)
    COGNITIVE_INPLACE_UNARY(trunc,  can_float_math, trunc)
    COGNITIVE_INPLACE_UNARY(round,  can_float_math, round)
    COGNITIVE_INPLACE_UNARY(sin, can_float_math, sin)
    COGNITIVE_INPLACE_UNARY(cos, can_float_math, cos)
    COGNITIVE_INPLACE_UNARY(tan, can_float_math, tan)
    COGNITIVE_INPLACE_UNARY(asin, can_float_math, asin)
    COGNITIVE_INPLACE_UNARY(acos, can_float_math, acos)
    COGNITIVE_INPLACE_UNARY(atan, can_float_math, atan)
    COGNITIVE_INPLACE_UNARY(sinh, can_float_math, sinh)
    COGNITIVE_INPLACE_UNARY(cosh, can_float_math, cosh)
    COGNITIVE_INPLACE_UNARY(tanh, can_float_math, tanh)
    COGNITIVE_INPLACE_UNARY(asinh, can_float_math, asinh)
    COGNITIVE_INPLACE_UNARY(acosh, can_float_math, acosh)
    COGNITIVE_INPLACE_UNARY(atanh, can_float_math, atanh)
    COGNITIVE_INPLACE_UNARY(cbrt, can_float_math, cbrt)
    COGNITIVE_INPLACE_UNARY(rsqrt, can_float_math, rsqrt)
    COGNITIVE_INPLACE_UNARY(reciprocal, can_float_math, reciprocal)
    COGNITIVE_INPLACE_UNARY(log2, can_float_math, log2)
    COGNITIVE_INPLACE_UNARY(log10, can_float_math, log10)
    COGNITIVE_INPLACE_UNARY(exp2, can_float_math, exp2)
#undef COGNITIVE_INPLACE_UNARY

    template<typename T>
    tensor<T>& tensor<T>::clamp_(const T& lo, const T& hi) requires properties::can_order<T> {
        float alpha = 0, beta = 0;
        if constexpr (properties::can_cast<T, float>) { alpha = static_cast<float>(lo); beta = static_cast<float>(hi); }
        const auto alg = hi < lo ? backend::unary_alg::none : backend::unary_alg::clip;
        apply_unary_inplace(functor::clamp_to<T, true, true>{lo, hi}, alg, "clamp_()", alpha, beta);
        return *this;
    }
    template<typename T>
    tensor<T>& tensor<T>::clamp_min_(const T& lo) requires properties::can_order<T> {
        apply_unary_inplace(functor::clamp_to<T, true, false>{lo, lo}, backend::unary_alg::none, "clamp_min_()");
        return *this;
    }
    template<typename T>
    tensor<T>& tensor<T>::clamp_max_(const T& hi) requires properties::can_order<T> {
        apply_unary_inplace(functor::clamp_to<T, false, true>{hi, hi}, backend::unary_alg::none, "clamp_max_()");
        return *this;
    }

    template<typename T>
    tensor<T>& tensor<T>::maximum_(const tensor& other) requires properties::can_order<T> {
        apply_inplace(other, functor::maximum{}, "maximum_()");
        return *this;
    }
    template<typename T>
    tensor<T>& tensor<T>::minimum_(const tensor& other) requires properties::can_order<T> {
        apply_inplace(other, functor::minimum{}, "minimum_()");
        return *this;
    }

    template<typename T>
    tensor<T>& tensor<T>::pow_(const tensor& exponent) requires properties::can_float_math<T> {
        apply_inplace(exponent, functor::power{}, "pow_()");
        return *this;
    }
}
