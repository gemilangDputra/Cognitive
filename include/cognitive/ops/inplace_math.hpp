#pragma once

#include <string_view>

#include <cognitive/autograd/mode.hpp>
#include <cognitive/backend/blas.hpp>
#include <cognitive/backend/onednn.hpp>
#include <cognitive/backend/selection.hpp>
#include <cognitive/detail/iterate.hpp>
#include <cognitive/log/report.hpp>
#include <cognitive/ops/functors.hpp>
#include <cognitive/ops/inplace.hpp>
#include <cognitive/ops/unary_math.hpp>
#include <cognitive/properties/is_contiguous.hpp>
#include <cognitive/tensor/declaration.hpp>

/**
 * @file inplace_math.hpp
 * @brief `neg_ abs_ sign_ square_ sqrt_ exp_ log_ floor_ ceil_ trunc_ round_ clamp_ clamp_min_ clamp_max_
 *        maximum_ minimum_`: the element-wise math functions writing into the tensor itself.
 *
 * Same contract as `+=`: the result is written through every handle on the storage,
 * nothing is recorded for autograd (a tensor that requires grad is reported as a
 * warning), a const view is an error, and a stride-0 (broadcast) target is warned about.
 *
 * Backends, when the target is one packed row-major run: BLAS `scal` for `neg_`
 * (float, double); oneDNN eltwise for abs / square / sqrt / exp / log / clamp on large
 * `float` tensors (source and destination may be the same memory).
 */

namespace cognitive {
    template<typename T>
    template<class Op>
    void tensor<T>::apply_unary_inplace(Op op, backend::unary_alg alg, std::string_view where, float alpha, float beta) {
        require_storage(where);
        require_writable(where);
        if (requires_grad() && autograd::is_grad_enabled()) log::warn<log::code::inplace_requires_grad>(where);
        warn_if_broadcast(where);
        if (size_ == 0) return;

        auto out = data_->request_write();
        T* po = out.data();
        const bool packed = layout_ == cognitive::layout::row_major && properties::is_contiguous(*this);

#if COGNITIVE_HAS_ONEDNN
        if constexpr (backend::onednn_scalar<T>) {
            if (packed && alg != backend::unary_alg::none && backend::onednn_enabled() &&
                size_ >= backend::onednn_min_elements) {
                T* p = po + geo_.offset;
                if (backend::eltwise(alg, p, p, size_, alpha, beta)) {
                    backend::note(backend::kind::onednn);
                    return;
                }
            }
        }
#else
        (void)alpha; (void)beta; (void)alg; (void)packed;
#endif
        backend::note(backend::kind::native);
        detail::for_each_offset(geo_.shape, [&](std::size_t i) { po[i] = static_cast<T>(op(po[i])); },
                                detail::operand{&geo_.stride, geo_.offset});
    }

    template<typename T>
    tensor<T>& tensor<T>::neg_() requires properties::can_neg<T> {
        require_storage("neg_()");
#if COGNITIVE_HAS_BLAS
        if constexpr (backend::blas_scalar<T>) {
            if (backend::blas_enabled() && size_ > 0 && layout_ == cognitive::layout::row_major &&
                properties::is_contiguous(*this) && !read_only_) {
                if (requires_grad() && autograd::is_grad_enabled()) log::warn<log::code::inplace_requires_grad>("neg_()");
                auto out = data_->request_write();
                if (backend::scal(size_, static_cast<T>(-1), out.data() + geo_.offset)) {
                    backend::note(backend::kind::blas);
                    return *this;
                }
            }
        }
#endif
        apply_unary_inplace([](const T& x) { return static_cast<T>(-x); }, backend::unary_alg::none, "neg_()");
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
#undef COGNITIVE_INPLACE_UNARY

    template<typename T>
    tensor<T>& tensor<T>::clamp_(const T& lo, const T& hi) requires properties::can_order<T> {
        float alpha = 0, beta = 0;
        if constexpr (properties::can_cast<T, float>) { alpha = static_cast<float>(lo); beta = static_cast<float>(hi); }
        const auto alg = hi < lo ? backend::unary_alg::none : backend::unary_alg::clip;
        apply_unary_inplace([&](const T& x) { T m = x; if (m < lo) m = lo; if (hi < m) m = hi; return m; },
                            alg, "clamp_()", alpha, beta);
        return *this;
    }
    template<typename T>
    tensor<T>& tensor<T>::clamp_min_(const T& lo) requires properties::can_order<T> {
        apply_unary_inplace([&](const T& x) { return x < lo ? lo : x; }, backend::unary_alg::none, "clamp_min_()");
        return *this;
    }
    template<typename T>
    tensor<T>& tensor<T>::clamp_max_(const T& hi) requires properties::can_order<T> {
        apply_unary_inplace([&](const T& x) { return hi < x ? hi : x; }, backend::unary_alg::none, "clamp_max_()");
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
}
