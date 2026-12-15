#pragma once

#include <array>
#include <memory>
#include <string_view>
#include <vector>

#include <cognitive/autograd/record.hpp>
#include <cognitive/ops/arithmetic.hpp>
#include <cognitive/ops/elementwise.hpp>
#include <cognitive/ops/extreme_order.hpp>
#include <cognitive/ops/reduce.hpp>
#include <cognitive/ops/reduce_dim.hpp>
#include <cognitive/shape/validate.hpp>
#include <cognitive/tensor/core.hpp>

/**
 * @file extrema.hpp
 * @brief max() / min(), over everything or along one dimension.
 *
 * Only `T < T` is needed. `better(candidate, best)` says whether the
 * candidate replaces the current best: `best < candidate` for max,
 * `candidate < best` for min. The first of equal elements wins.
 *
 * Gradients: `max()` / `min()` over everything share the gradient evenly
 * between tied elements; the `dim` versions send it to the element that won
 * (the first one).
 *
 * NaN: it beats every number wherever it sits (the first NaN of the scan wins), so `max()` / `min()` give NaN
 * when the input has one, like `maximum()` and `norm()` (ops/extreme_order.hpp). The gradient of `max()` /
 * `min()` is then shared between the NaN elements.
 */

namespace cognitive::detail {
    /// The extreme element of a non-empty tensor.
    template<typename T, typename Better>
    T extreme_value(const tensor<T>& t, Better better, std::string_view where) {
        if (t.size() == 0) log::raise<log::code::reduce_empty>(where, shape_text(t.shape()));
        const auto in = t.request_read();
        const T* p = in.data();
        std::size_t best_at = t.offset();
        bool first = true;
        for_each_offset(t.shape(),
                        [&](std::size_t i) {
                            if (first) { best_at = i; first = false; }
                            else if (extreme_replaces(p[i], p[best_at], better)) best_at = i;
                        },
                        operand{&t.stride(), t.offset()});
        return p[best_at];
    }

    template<typename T, typename Better>
    tensor<T> extremum(const tensor<T>& t, Better better, std::string_view where, std::string_view name) {
        const T best = extreme_value(t, better, where);
        tensor<T> out = tensor<T>::full({}, best);

        if constexpr (autograd::differentiable<T>) {
            if (autograd::needs_graph(t)) {
                autograd::record(out, std::string(name), std::array{&t}, {&t}, [a = t, best](const tensor<T>& grad) {
                    // 1 where the element equals the extreme (where it is a NaN, when the extreme is a NaN),
                    // shared evenly between ties.
                    const bool nan_extreme = is_nan_value(best);
                    const tensor<T> mask = map_apply(a, [&best, nan_extreme](const T& x) {
                        return (nan_extreme ? is_nan_value(x) : x == best) ? T{1} : T{};
                    });
                    const T ties = mask.sum().item();
                    autograd::grad_list<T> r;
                    if (ties == T{}) r.emplace_back(tensor<T>::zeros(a.shape()));   // nothing matches: no share to give
                    else r.emplace_back(mask * (grad / ties));
                    return r;
                });
            }
        }
        return out;
    }

    template<typename T, typename Better>
    tensor<T> extremum_dim(const tensor<T>& t, std::ptrdiff_t dim, bool keepdim, Better better,
                           std::string_view where, std::string_view name) {
        const std::size_t d = shape::normalize_dim(dim, t.ndim(), where);
        const std::size_t length = t.shape()[d];
        const std::size_t lanes = numel_unchecked(without_dim(t.shape(), d));
        if (length == 0 && lanes > 0) log::raise<log::code::reduce_empty>(where, shape_text(t.shape()));

        // Position of the winner inside each lane, in output order (needed by backward).
        auto winners = std::make_shared<std::vector<std::size_t>>();
        winners->reserve(lanes);
        tensor<T> out = reduce_dim<T>(t, d, keepdim, [&](const T* p, std::size_t step, std::size_t n) {
            std::size_t best_at = 0;
            for (std::size_t k = 1; k < n; ++k) {
                if (extreme_replaces(p[k * step], p[best_at * step], better)) best_at = k;
            }
            winners->push_back(best_at);
            return p[best_at * step];
        });

        if constexpr (autograd::differentiable<T>) {
            if (autograd::needs_graph(t)) {
                autograd::record(out, std::string(name), std::array{&t},
                                 [shape = t.shape(), d, keepdim, winners](const tensor<T>& grad) {
                    const tensor<T> g = keepdim ? grad : grad.unsqueeze(static_cast<std::ptrdiff_t>(d));
                    tensor<T> result = tensor<T>::zeros(shape);
                    if (result.size() > 0) {
                        const shape_t g_stride = without_dim(g.stride(), d);
                        const shape_t r_stride = without_dim(result.stride(), d);
                        const std::size_t r_step = result.stride()[d];
                        const std::size_t lane_count = winners->size();
                        const auto in = g.request_read();
                        auto write = result.request_write();
                        std::size_t lane = 0;
                        for_each_offset(without_dim(shape, d),
                                        [&](std::size_t from, std::size_t to) {
                                            if (lane < lane_count) write.data()[to + (*winners)[lane] * r_step] = in.data()[from];
                                            ++lane;
                                        },
                                        operand{&g_stride, g.offset()}, operand{&r_stride, 0});
                    }
                    autograd::grad_list<T> r;
                    r.emplace_back(std::move(result));
                    return r;
                });
            }
        }
        return out;
    }
}

namespace cognitive {
    template<typename T>
    tensor<T> tensor<T>::max() const requires properties::can_less<T> {
        return detail::extremum(*this, [](const T& candidate, const T& best) { return best < candidate; }, "max()", "Max");
    }

    template<typename T>
    tensor<T> tensor<T>::min() const requires properties::can_less<T> {
        return detail::extremum(*this, [](const T& candidate, const T& best) { return candidate < best; }, "min()", "Min");
    }

    template<typename T>
    tensor<T> tensor<T>::max(std::ptrdiff_t dim, bool keepdim) const requires properties::can_less<T> {
        return detail::extremum_dim(*this, dim, keepdim,
                                    [](const T& candidate, const T& best) { return best < candidate; }, "max()", "MaxDim");
    }

    template<typename T>
    tensor<T> tensor<T>::min(std::ptrdiff_t dim, bool keepdim) const requires properties::can_less<T> {
        return detail::extremum_dim(*this, dim, keepdim,
                                    [](const T& candidate, const T& best) { return candidate < best; }, "min()", "MinDim");
    }
}
