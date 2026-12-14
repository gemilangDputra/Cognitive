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

#include <cognitive/core/text.hpp>          // shape_text
#include <cognitive/log/report.hpp>         // log::raise
#include <cognitive/ops/clamp.hpp>          // clamp()
#include <cognitive/ops/extrema.hpp>        // max(dim, keepdim)
#include <cognitive/ops/reduce.hpp>         // sum(dim, keepdim), mean(), sum()
#include <cognitive/ops/unary_math.hpp>     // exp(), log()
#include <cognitive/tensor/core.hpp>        // tensor, operator -, *
#include <cognitive_learn/loss/reduction.hpp>
#include <cognitive_learn/module.hpp>

namespace cognitive::learn::loss {
    /// Cross-entropy for probabilities. `prediction` must already be softmax output.
    template<typename T>
    tensor<T> categorical_cross_entropy(const tensor<T>& prediction, const tensor<T>& target,
                                        reduction how = reduction::mean) {
        if (prediction.shape() != target.shape()) {
            log::raise<log::code::loss_shape_mismatch>("categorical_cross_entropy()",
                                                       cognitive::shape_text(prediction.shape()),
                                                       cognitive::shape_text(target.shape()));
        }

        const tensor<T> clipped = cognitive::clamp(prediction, T{1e-12}, T{1});
        const tensor<T> per_sample = -(target * clipped.log()).sum(-1);
        return detail::apply_reduction(per_sample, how, "categorical_cross_entropy");
    }

    /// Cross-entropy for raw scores (logits), using the numerically stable log-softmax.
    template<typename T>
    tensor<T> categorical_cross_entropy_with_logits(const tensor<T>& logits, const tensor<T>& target,
                                                    reduction how = reduction::mean) {
        if (logits.shape() != target.shape()) {
            log::raise<log::code::loss_shape_mismatch>("categorical_cross_entropy_with_logits()",
                                                       cognitive::shape_text(logits.shape()),
                                                       cognitive::shape_text(target.shape()));
        }

        const tensor<T> shifted = logits - logits.max(-1, true);
        const tensor<T> log_probs = shifted - shifted.exp().sum(-1, true).log();
        const tensor<T> per_sample = -(target * log_probs).sum(-1);
        return detail::apply_reduction(per_sample, how, "categorical_cross_entropy_with_logits");
    }
}