#pragma once

/**
 * @file loss/nll.hpp
 * @brief Negative log likelihood from log-probabilities and class indices: `nll(log_probs, target, reduction, dim)`.
 *
 * `target` has the shape of `log_probs` without dimension `dim` and holds one class index per sample.
 *     e = -log_probs[target]      mean: L = mean(e)    sum: L = sum(e)    none: e
 */

#include <cognitive/geometry/text.hpp>          // shape_text
#include <cognitive/log/report.hpp>             // log::raise
#include <cognitive/geometry/validate.hpp>      // shape::normalize_dim
#include <cognitive/ops/clamp.hpp>              // clamp()
#include <cognitive/ops/reduce.hpp>
#include <cognitive/ops/unary_math.hpp>
#include <cognitive_learn/loss/one_hot.hpp>
#include <limits>
#include <cognitive_learn/loss/reduction.hpp>
#include <cognitive_learn/module.hpp>

namespace cognitive::learn::loss {
    /// `log_probs` must already be logarithms (log-softmax output). For raw scores use
    /// `sparse_categorical_cross_entropy_with_logits`.
    template<typename T, typename I, device::kind D = device::kind::cpu>
    tensor<T, D> nll(const tensor<T, D>& log_probs, const tensor<I, D>& target,
                  reduction how = reduction::mean, std::ptrdiff_t dim = -1) {
        const std::size_t d = shape::normalize_dim(dim, log_probs.ndim(), "nll()");
        const tensor<T, D> one_hot = detail::one_hot_targets<T>(log_probs.shape(), target, d, "nll()");
        // -inf (the log of 0) in a class that is not the target must not turn 0 * -inf into NaN.
        const tensor<T, D> finite = log_probs.clamp(std::numeric_limits<T>::lowest(),
                                                  std::numeric_limits<T>::max());
        const tensor<T, D> per_sample = -(one_hot * finite).sum(static_cast<std::ptrdiff_t>(d));
        return detail::apply_reduction(per_sample, how, "nll");
    }
}
