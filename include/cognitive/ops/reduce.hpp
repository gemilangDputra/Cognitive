#pragma once

#include <array>

#include <cognitive/autograd/record.hpp>
#include <cognitive/ops/accumulate.hpp>
#include <cognitive/ops/arithmetic.hpp>
#include <cognitive/shape/validate.hpp>
#include <cognitive/tensor/declaration.hpp>

/**
 * @file reduce.hpp
 * @brief Reductions: sum() / sum(dim) and mean() / mean(dim).
 */

namespace cognitive {
    template<typename T>
    tensor<T> tensor<T>::sum() const requires properties::can_add<T> {
        T total{};
        {
            const auto in = request_read();
            detail::for_each_offset(geo_.shape, [&](std::size_t i) { total = static_cast<T>(total + in.data()[i]); },
                                    detail::operand{&geo_.stride, geo_.offset});
        }
        tensor out = full({}, total);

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

        shape_t kept = geo_.shape;
        kept[d] = 1;
        tensor reduced = zeros(kept);
        detail::accumulate_into(reduced.broadcast_to(geo_.shape), *this);   // stride 0 on `d`: sums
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
        return sum() / static_cast<T>(size_);   // an empty fractional tensor gives 0 / 0 = nan, like numpy
    }

    template<typename T>
    tensor<T> tensor<T>::mean(std::ptrdiff_t dim, bool keepdim) const requires properties::can_mean<T> {
        const std::size_t d = shape::normalize_dim(dim, ndim(), "mean()");
        if constexpr (!properties::keeps_fraction<T>) {
            if (geo_.shape[d] == 0) log::raise<log::code::reduce_empty>("mean()", shape_text(geo_.shape));
        }
        return sum(dim, keepdim) / static_cast<T>(geo_.shape[d]);
    }
}
