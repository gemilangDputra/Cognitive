#pragma once

/**
 * @file loss/kl_divergence.hpp
 * @brief Kullback-Leibler divergence KL(target || prediction).
 *
 *     e = sum_k target_k * (log target_k - log p_k)     one value per sample
 *     mean: L = mean(e)    sum: L = sum(e)    none: e (no class dimension)
 *
 * `target` holds probabilities. A target of 0 adds 0.
 */

#include <cognitive/geometry/text.hpp>          // shape_text
#include <cognitive/log/report.hpp>             // log::raise
#include <cognitive/geometry/validate.hpp>      // shape::normalize_dim
#include <cognitive/ops/clamp.hpp>
#include <cognitive/ops/reduce.hpp>
#include <cognitive/ops/unary_math.hpp>
#include <cognitive_learn/loss/log_softmax.hpp>
#include <cognitive_learn/loss/reduction.hpp>
#include <cognitive_learn/module.hpp>

namespace cognitive::learn::loss {
    namespace detail {
        template<typename T, device::kind D = device::kind::cpu>
        tensor<T, D> kl_from_log_probs(const tensor<T, D>& log_probs, const tensor<T, D>& target,
                                    reduction how, std::ptrdiff_t dim) {
            const tensor<T, D> log_target = target.clamp(T{1e-12}, T{1}).log();
            const tensor<T, D> per_sample = (target * (log_target - log_probs)).sum(dim);
            return apply_reduction(per_sample, how, "kl_divergence");
        }
    }

    /// `prediction` holds probabilities (softmax output). `dim` is the class dimension.
    template<typename T, device::kind D = device::kind::cpu>
    tensor<T, D> kl_divergence(const tensor<T, D>& prediction, const tensor<T, D>& target,
                            reduction how = reduction::mean, std::ptrdiff_t dim = -1) {
        if (prediction.shape() != target.shape()) {
            log::raise<log::code::loss_shape_mismatch>("kl_divergence()", cognitive::shape_text(prediction.shape()),
                                                       cognitive::shape_text(target.shape()));
        }
        const auto d = static_cast<std::ptrdiff_t>(shape::normalize_dim(dim, prediction.ndim(), "kl_divergence()"));
        const tensor<T, D> log_probs = prediction.clamp(T{1e-12}, T{1}).log();
        return detail::kl_from_log_probs(log_probs, target, how, d);
    }

    /// The same for raw scores (logits), using the stable log-softmax. `target` is still probabilities.
    template<typename T, device::kind D = device::kind::cpu>
    tensor<T, D> kl_divergence_with_logits(const tensor<T, D>& logits, const tensor<T, D>& target,
                                        reduction how = reduction::mean, std::ptrdiff_t dim = -1) {
        if (logits.shape() != target.shape()) {
            log::raise<log::code::loss_shape_mismatch>("kl_divergence_with_logits()",
                                                       cognitive::shape_text(logits.shape()),
                                                       cognitive::shape_text(target.shape()));
        }
        const auto d = static_cast<std::ptrdiff_t>(shape::normalize_dim(dim, logits.ndim(), "kl_divergence_with_logits()"));
        return detail::kl_from_log_probs(detail::log_softmax(logits, d), target, how, d);
    }
}
