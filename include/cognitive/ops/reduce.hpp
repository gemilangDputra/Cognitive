#pragma once

#include <array>
#include <vector>

#include <cognitive/autograd/record.hpp>
#include <cognitive/kernel/native/accumulate.hpp>
#include <cognitive/ops/arithmetic.hpp>
#include <cognitive/kernel/native/elementwise.hpp>
#include <cognitive/kernel/native/sum_accumulator.hpp>
#include <cognitive/geometry/validate.hpp>
#include <cognitive/tensor/core.hpp>
#include <cognitive/kernel/impl/reduce.hpp>

/**
 * @file reduce.hpp
 * @brief Reductions: sum() / sum(dim) and mean() / mean(dim).
 *
 * The running sum is kept in a wider type than the elements and compensated for floating point
 * (kernel/native/sum_accumulator.hpp), so `int8_t` sums do not wrap, `float` sums do not lose small terms and a `half`
 * mean does not go through an infinite sum. The result still has the element type: a sum of integers that does
 * not fit it is reported as an overflow.
 */

namespace cognitive {
    template<typename T>
    tensor<T> tensor<T>::sum() const requires properties::can_add<T> {
        detail::sum_accumulator<T> acc;
        {
            const auto in = request_read();
            detail::for_each_offset(geo_.shape, [&](std::size_t i) { acc.add(in.data()[i]); },
                                    detail::operand{&geo_.stride, geo_.offset});
        }
        tensor out = full({}, acc.sum());

        if constexpr (autograd::differentiable<T>) {
            if (autograd::needs_graph(*this)) {
                autograd::record(out, "Sum", std::array{this}, [shape = geo_.shape](const tensor& grad) {
                    autograd::grad_list<T> r;
                    r.emplace_back(grad.expand(shape));
                    return r;
                });
            }
        }
        return out;
    }

    template<typename T>
    tensor<T> tensor<T>::sum(std::ptrdiff_t dim, bool keepdim) const requires properties::can_add<T> {
        const std::size_t d = shape::normalize_dim(dim, ndim(), "sum()");

        tensor reduced = detail::sum_along(*this, d, false);
        tensor out = keepdim ? reduced : reduced.squeeze(static_cast<std::ptrdiff_t>(d));

        if constexpr (autograd::differentiable<T>) {
            if (autograd::needs_graph(*this)) {
                autograd::record(out, "SumDim", std::array{this},
                                 [shape = geo_.shape, d, keepdim](const tensor& grad) {
                    autograd::grad_list<T> r;
                    const tensor spread = keepdim ? grad : grad.unsqueeze(static_cast<std::ptrdiff_t>(d));
                    r.emplace_back(spread.expand(shape));
                    return r;
                });
            }
        }
        return out;
    }

    template<typename T>
    tensor<T> tensor<T>::mean() const requires properties::can_mean<T> {
        if constexpr (!properties::keeps_fraction<T>) {
            if (size_ == 0) log::raise<log::code::reduce_empty>("mean()", shape_text(geo_.shape));
        }
        detail::sum_accumulator<T> acc;
        {
            const auto in = request_read();
            detail::for_each_offset(geo_.shape, [&](std::size_t i) { acc.add(in.data()[i]); },
                                    detail::operand{&geo_.stride, geo_.offset});
        }
        const std::size_t count = size_;
        tensor out = full({}, acc.mean_over(count));   // an empty fractional tensor gives 0 / 0 = nan, like numpy

        if constexpr (autograd::differentiable<T>) {
            if (autograd::needs_graph(*this)) {
                autograd::record(out, "Mean", std::array{this}, [shape = geo_.shape, count](const tensor& grad) {
                    // divide in the wide type: `count` need not be representable in `T`
                    using wide = typename detail::sum_accumulator<T>::wide;
                    autograd::grad_list<T> r;
                    const tensor share = detail::map_apply(grad, [count](const T& g) {
                        return static_cast<T>(static_cast<wide>(g) / static_cast<wide>(count));
                    });
                    r.emplace_back(share.expand(shape));
                    return r;
                });
            }
        }
        return out;
    }

    template<typename T>
    tensor<T> tensor<T>::mean(std::ptrdiff_t dim, bool keepdim) const requires properties::can_mean<T> {
        const std::size_t d = shape::normalize_dim(dim, ndim(), "mean()");
        if constexpr (!properties::keeps_fraction<T>) {
            if (geo_.shape[d] == 0) log::raise<log::code::reduce_empty>("mean()", shape_text(geo_.shape));
        }
        tensor reduced = detail::sum_along(*this, d, true);
        tensor out = keepdim ? reduced : reduced.squeeze(static_cast<std::ptrdiff_t>(d));

        if constexpr (autograd::differentiable<T>) {
            if (autograd::needs_graph(*this)) {
                autograd::record(out, "MeanDim", std::array{this},
                                 [shape = geo_.shape, d, keepdim, count = geo_.shape[d]](const tensor& grad) {
                    using wide = typename detail::sum_accumulator<T>::wide;
                    autograd::grad_list<T> r;
                    const tensor share = detail::map_apply(grad, [count](const T& g) {
                        return static_cast<T>(static_cast<wide>(g) / static_cast<wide>(count));
                    });
                    const tensor spread = keepdim ? share : share.unsqueeze(static_cast<std::ptrdiff_t>(d));
                    r.emplace_back(spread.expand(shape));
                    return r;
                });
            }
        }
        return out;
    }
}
