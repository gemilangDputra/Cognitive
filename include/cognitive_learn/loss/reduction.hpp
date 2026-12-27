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
    }
}