#pragma once

/**
 * @file loss/reduction.hpp
 * @brief How per-element (or per-sample) losses are combined into one result.
 *
 *   mean: average over all elements of the loss
 *   sum:  total over all elements
 *   none: keep the loss values as they are, with no reduction
 *
 * Shared by every loss function. Loss functions call `detail::apply_reduction` at
 * the end, so each mode behaves the same across mse, mae, and the cross-entropies.
 */

#include <stdexcept>
#include <string>

#include <cognitive/log/report.hpp>         // log::raise
#include <cognitive/ops/reduce.hpp>
#include <cognitive/tensor/core.hpp>
#include <cognitive_learn/module.hpp>

#include <cognitive/backend/selection.hpp>   // selector
#include <cognitive/ops/matmul.hpp>          // matmul<B>

namespace cognitive::learn::loss {
    /// How the per-element losses are combined.
    enum class reduction {
        mean,   ///< average over all elements (default for loss functions)
        sum,    ///< total over all elements
        none    ///< keep one loss per element
    };

    namespace detail {
        /// Applies `how` to a tensor of losses. `where` names the caller for the error message.
        template<typename T, device::kind D = device::kind::cpu>
        tensor<T, D> apply_reduction(const tensor<T, D>& losses, reduction how, const char* where) {
            switch (how) {
                case reduction::mean: return losses.mean();
                case reduction::sum:  return losses.sum();
                case reduction::none: return losses;
            }
            log::raise<log::code::reduction_unknown>(where, static_cast<int>(how));
        }

        /// The reduction on the named CPU backend `B`, as one matrix product of the flattened losses (a row)
        /// with a column of ones (`sum`) or of 1/N (`mean`). `matmul<B>` is strict and hands the gradient to `B`.
        /// `native` keeps `sum()` / `mean()`: they are native kernels already, with compensated summation.
        template<backend::selector B, typename T>
        tensor<T> apply_reduction_on(const tensor<T>& losses, reduction how, const char* where) {
            if constexpr (std::same_as<B, backend::native>) return apply_reduction(losses, how, where);
            if (how != reduction::mean && how != reduction::sum) return apply_reduction(losses, how, where);
            const std::size_t count = losses.size();
            if (count == 0) return apply_reduction(losses, how, where);   // nothing to compute
            const auto n = static_cast<std::ptrdiff_t>(count);
            const T weight = how == reduction::mean ? T(1) / static_cast<T>(count) : T(1);
            const tensor<T> column = tensor<T>::full(shape_t{count, 1}, weight);
            return cognitive::matmul<B>(losses.reshape({1, n}), column).reshape({});
        }
    }
}