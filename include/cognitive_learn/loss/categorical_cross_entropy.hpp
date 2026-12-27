#pragma once

/**
 * @file loss/categorical_cross_entropy.hpp
 * @brief Categorical cross-entropy: two entry points, one per kind of input.
 *
 *   categorical_cross_entropy(prediction, target, reduction)
 *       prediction holds PROBABILITIES (softmax output). Each probability is clipped
 *       to [1e-12, 1] before the logarithm, so log(0) cannot occur.
 *
 *   categorical_cross_entropy_with_logits(logits, target, reduction)
 *       logits are raw scores. Uses the stable log-softmax, so large values are safe.
 *
 *   Both: the last dimension holds the classes.
 *     e = -sum_k target_k * log p_k     one value per sample
 *     mean: L = mean(e)    sum: L = sum(e)    none: e (no class dimension)
 *
 * Gradient with respect to the logits (with_logits): softmax(z) * sum_k(target_k) - target,
 * scaled by 1/N for `mean`. Sparse targets (class indices) are a separate function.
 */

#include <stdexcept>

#include <cognitive/geometry/text.hpp>          // shape_text
#include <cognitive/log/report.hpp>         // log::raise
#include <cognitive/ops/clamp.hpp>          // clamp()
#include <cognitive/ops/extrema.hpp>        // max(dim, keepdim)
#include <cognitive/ops/reduce.hpp>         // sum(dim, keepdim), mean(), sum()
#include <cognitive/ops/unary_math.hpp>     // exp(), log()
#include <cognitive/geometry/validate.hpp>     // shape::normalize_dim
#include <cognitive/tensor/core.hpp>        // tensor, operator -, *
#include <cstddef>
#include <cognitive_learn/loss/log_softmax.hpp>
#include <cognitive_learn/loss/reduction.hpp>
#include <cognitive_learn/module.hpp>

namespace cognitive::learn::loss {
    /**
     * @brief Cross-entropy for probabilities. `prediction` must already be softmax output.
     * @param dim the class dimension. The default -1 is the last one, i.e. rows of {batch, classes}.
     *            For columns of {classes, batch} pass 0.
     */
    template<typename T, device::kind D = device::kind::cpu>
    tensor<T, D> categorical_cross_entropy(const tensor<T, D>& prediction, const tensor<T, D>& target,
                                        reduction how = reduction::mean, std::ptrdiff_t dim = -1) {
        if (prediction.shape() != target.shape()) {
            log::raise<log::code::loss_shape_mismatch>("categorical_cross_entropy()",
                                                       cognitive::shape_text(prediction.shape()),
                                                       cognitive::shape_text(target.shape()));
        }

        const std::size_t d = shape::normalize_dim(dim, prediction.ndim(), "categorical_cross_entropy()");
        const tensor<T, D> clipped = prediction.clamp(T{1e-12}, T{1});
        const tensor<T, D> per_sample = -(target * clipped.log()).sum(static_cast<std::ptrdiff_t>(d));
        return detail::apply_reduction(per_sample, how, "categorical_cross_entropy");
    }

    /// Cross-entropy for raw scores (logits), using the numerically stable log-softmax.
    template<typename T, device::kind D = device::kind::cpu>
    tensor<T, D> categorical_cross_entropy_with_logits(const tensor<T, D>& logits, const tensor<T, D>& target,
                                                    reduction how = reduction::mean, std::ptrdiff_t dim = -1) {
        if (logits.shape() != target.shape()) {
            log::raise<log::code::loss_shape_mismatch>("categorical_cross_entropy_with_logits()",
                                                       cognitive::shape_text(logits.shape()),
                                                       cognitive::shape_text(target.shape()));
        }

        const std::size_t d = shape::normalize_dim(dim, logits.ndim(), "categorical_cross_entropy_with_logits()");
        const auto dd = static_cast<std::ptrdiff_t>(d);
        const tensor<T, D> log_probs = detail::log_softmax(logits, dd);
        const tensor<T, D> per_sample = -(target * log_probs).sum(dd);
        return detail::apply_reduction(per_sample, how, "categorical_cross_entropy_with_logits");
    }
}