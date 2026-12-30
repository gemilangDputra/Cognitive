#pragma once

#include <cognitive/ops/arithmetic.hpp>
#include <cognitive/kernel/blas/blas.hpp>
#include <cognitive/kernel/eigen/eigen.hpp>
#include <cognitive/kernel/onednn/onednn.hpp>
#include <cognitive/backend/selection.hpp>
#include <cognitive/geometry/iterate.hpp>
#include <cognitive/log/report.hpp>
#include <cognitive/kernel/native/elementwise.hpp>
#include <cognitive/kernel/native/functors.hpp>
#include <cognitive/properties/is_contiguous.hpp>
#include <cognitive/geometry/broadcast.hpp>
#include <cognitive/tensor/core.hpp>

/**
 * @file inplace.hpp
 * @brief `+= -= *= /=` with a tensor or a scalar on the right.
 *
 * The right side is broadcast to the shape of the tensor being written, and
 * may not make it bigger. If it is a view of the same storage it is copied
 * first (the lock is not recursive). With grad mode on the operation is recorded
 * when the target is a result (not a leaf); otherwise it is an error. Handles made
 * before the write are then stale and autograd refuses them.
 *
 * Integer elements are checked (kernel/native/checked.hpp): signed overflow and division by zero throw, and nothing is
 * written when they do.
 *
 * Backends (when the target is one packed run and the operands allow it):
 * BLAS `axpy` for `+=` / `-=` of an equal-shaped operand and `scal` for `*=` by
 * a scalar (float, double); oneDNN binary for large `float` operands.
 */

#include <functional>
#include <optional>

namespace cognitive {
    template<typename T>
    template<class Op>
    void tensor<T>::apply_inplace(const tensor& rhs, Op op, std::string_view where) {
        require_storage(where);
        require_writable(where);

        const shape_t joint = shape::broadcast_shapes(geo_.shape, rhs.shape(), where);
        if (joint != geo_.shape) {
            log::raise<log::code::inplace_shape>(where, shape_text(geo_.shape), shape_text(rhs.shape()),
                                                 shape_text(joint), shape_text(geo_.shape));
        }
        warn_if_broadcast(where);
        if (size_ == 0) return;

        // In a recorded graph only `+= -= *= /=` work, on a result (never a leaf or a view of one). A tensor
        // without grad must own its storage alone: other handles could not be told about the change.
        const bool recorded = autograd::needs_graph(*this, rhs);
        constexpr bool has_rule = std::is_same_v<Op, functor::plus> || std::is_same_v<Op, functor::minus> ||
                                  std::is_same_v<Op, functor::multiplies> || std::is_same_v<Op, functor::divides>;
        if (recorded) {
            bool repeats = false;
            for (std::size_t d = 0; d < geo_.shape.size(); ++d) repeats |= geo_.shape[d] > 1 && geo_.stride[d] == 0;
            if (!has_rule || repeats || data_->is_leaf() || (!requires_grad() && data_.use_count() > 1)) {
                log::raise<log::code::inplace_requires_grad>(where);
            }
        }

        // The backward needs the old values of both sides as they were: copy only what is overwritten.
        const tensor operand = rhs.shares_storage_with(*this) ? rhs.copy() : rhs;
        tensor next = detach();   // receives the graph node, attached after the write
        if constexpr (autograd::differentiable<T> && has_rule) {
            if (recorded) {
                constexpr bool reads_target = std::is_same_v<Op, functor::multiplies> || std::is_same_v<Op, functor::divides>;
                const tensor before = reads_target && operand.requires_grad() ? this->copy() : *this;
                if constexpr (std::is_same_v<Op, functor::plus>) detail::add_record(next, before, operand);
                else if constexpr (std::is_same_v<Op, functor::minus>) detail::sub_record(next, before, operand);
                else if constexpr (std::is_same_v<Op, functor::multiplies>) detail::mul_record<backend::automatic>(next, before, operand);
                else detail::div_record<backend::automatic>(next, before, operand);
            }
        }

        const tensor source = operand.detach();
        const shape_t source_stride = shape::broadcast_stride(source.shape(), source.stride(), geo_.shape, where);

        struct attach {
            tensor& target;
            tensor& next;
            ~attach() {
                if (!next.grad_fn_) return;
                next.grad_fn_->output_version = target.data_->version();
                target.grad_fn_ = std::move(next.grad_fn_);
            }
        } const attach_node{*this, next};

        std::optional<device::cpu::read_access<T>> in;
        std::optional<device::cpu::write_access<T>> out;
        if (std::less<const void*>{}(source.storage_id(), storage_id())) {
            in.emplace(source.request_read());
            out.emplace(data_->request_write());
        } else {
            out.emplace(data_->request_write());
            in.emplace(source.request_read());
        }
        const T* pi = in->data();
        T* po = out->data();

        // Accelerators: the target must be one packed row-major run.
        if constexpr (functor::has_binary_alg<Op> || functor::has_eigen_binary<Op>) {
            if (layout_ == cognitive::layout::row_major && properties::is_contiguous(*this)) {
                [[maybe_unused]] const std::size_t n = size_;
                [[maybe_unused]] constexpr backend::binary_alg alg = functor::binary_alg_of<Op>();
                if constexpr (functor::has_binary_alg<Op>) {   // BLAS and oneDNN
#if COGNITIVE_HAS_BLAS
                if constexpr (backend::blas_scalar<T>) {
                    if (backend::blas_enabled()) {
                        const bool same_shape = source.shape() == geo_.shape && detail::is_flat(source);
                        if (same_shape && (alg == backend::binary_alg::add || alg == backend::binary_alg::sub)) {
                            backend::axpy(n, static_cast<T>(alg == backend::binary_alg::add ? 1 : -1),
                                          pi + source.offset(), po + geo_.offset);
                            backend::note(backend::kind::blas);
                            return;
                        }
                        if (source.size() == 1 && alg == backend::binary_alg::mul) {
                            backend::scal(n, pi[source.offset()], po + geo_.offset);
                            backend::note(backend::kind::blas);
                            return;
                        }
                    }
                }
#endif
#if COGNITIVE_HAS_ONEDNN
                if constexpr (backend::onednn_scalar<T>) {
                    if (backend::onednn_enabled() && n >= backend::onednn_min_elements && detail::is_flat(source)) {
                        T* dst = po + geo_.offset;   // dst aliases the first operand: oneDNN allows that for binary
                        if (backend::binary(alg, Op::commutative, dst, geo_.shape, pi + source.offset(), source.shape(),
                                            dst, geo_.shape)) {
                            backend::note(backend::kind::onednn);
                            return;
                        }
                    }
                }
#endif
                }
#if COGNITIVE_HAS_EIGEN
                if constexpr (backend::eigen_scalar<T>) {
                    constexpr backend::eigen_binary kind = functor::eigen_binary_of<Op>();
                    if constexpr (kind != backend::eigen_binary::none) {
                        // The source is one value or one packed run of the target's shape.
                        const bool number = source.size() == 1;
                        const bool full = source.shape() == geo_.shape && detail::is_flat(source);
                        if (backend::eigen_enabled() && n >= backend::eigen_min_elements && (number || full)) {
                            T* dst = po + geo_.offset;   // the target is also the first operand: element i only touches i
                            backend::binary<kind>(dst, false, pi + source.offset(), number, dst, n);
                            backend::note(backend::kind::eigen);
                            return;
                        }
                    }
                }
#endif
            }
        }
        backend::note(backend::kind::native);

        if constexpr (functor::checks_integer_arithmetic<Op> && std::is_integral_v<T>) {
            // Integer overflow / division by zero is an error: find it before the first element is written, so a
            // failing `a += b` leaves `a` as it was.
            detail::for_each_offset(geo_.shape, [&](std::size_t is, std::size_t io) { (void)op(po[io], pi[is]); },
                                    detail::operand{&source_stride, source.offset()},
                                    detail::operand{&geo_.stride, geo_.offset});
        }
        detail::for_each_offset(geo_.shape,
                                [&](std::size_t is, std::size_t io) { po[io] = static_cast<T>(op(po[io], pi[is])); },
                                detail::operand{&source_stride, source.offset()},
                                detail::operand{&geo_.stride, geo_.offset});
    }

#define COGNITIVE_COMPOUND_OPERATOR(SYMBOL, CONCEPT, FUNCTOR)                                               \
    template<typename T>                                                                           \
    tensor<T>& tensor<T>::operator SYMBOL##=(const tensor& rhs) requires properties::CONCEPT<T> {  \
        apply_inplace(rhs, FUNCTOR{}, "operator" #SYMBOL "=");                                      \
        return *this;                                                                              \
    }

    COGNITIVE_COMPOUND_OPERATOR(+, can_add, functor::plus)
    COGNITIVE_COMPOUND_OPERATOR(-, can_sub, functor::minus)
    COGNITIVE_COMPOUND_OPERATOR(*, can_mul, functor::multiplies)
    COGNITIVE_COMPOUND_OPERATOR(/, can_div, functor::divides)
#undef COGNITIVE_COMPOUND_OPERATOR
}
