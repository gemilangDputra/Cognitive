#pragma once

/**
 * @file loss/binary_cross_entropy.hpp
 * @brief Binary cross-entropy for targets in [0, 1], one value per element.
 *
 *   binary_cross_entropy(prediction, target, reduction)
 *       prediction holds PROBABILITIES. Clipped to [eps, 1 - eps] with eps the
 *       machine epsilon of T, so log(0) cannot occur.
 *
 *   binary_cross_entropy_with_logits(logits, target, reduction)
 *       logits are raw scores. Uses the stable form
 *           max(z, 0) - z * t + log(1 + exp(-|z|))
 *       so large positive and large negative values stay finite.
 *
 *   e_i = -(t_i log p_i + (1 - t_i) log(1 - p_i))          (probabilities)
 *   mean: L = mean(e)    sum: L = sum(e)    none: e (same shape as the input)
 *
 * Gradients: with probabilities, dL/dp_i = (p_i - t_i) / (p_i (1 - p_i)) inside the clip range
 * and zero outside it; with logits, dL/dz_i = sigmoid(z_i) - t_i. Both divided by N for `mean`.
 */

#include <limits>

#include <cognitive/geometry/text.hpp>          // shape_text
#include <cognitive/log/report.hpp>         // log::raise
#include <cognitive/ops/clamp.hpp>          // clamp()
#include <cognitive/ops/reduce.hpp>         // sum(), mean()
#include <cognitive/ops/unary_math.hpp>     // exp(), log(), abs()
#include <cognitive/properties/numeric_traits.hpp>
#include <cognitive/tensor/core.hpp>        // tensor, operator +, -, *
#include <cognitive_learn/loss/reduction.hpp>
#include <cognitive_learn/module.hpp>

namespace cognitive::learn::loss {
    /// Binary cross-entropy for probabilities. `prediction` must already be in (0, 1).
    template<typename T, device::kind D = device::kind::cpu>
    tensor<T, D> binary_cross_entropy(const tensor<T, D>& prediction, const tensor<T, D>& target,
                                   reduction how = reduction::mean) {
        if (prediction.shape() != target.shape()) {
            log::raise<log::code::loss_shape_mismatch>("binary_cross_entropy()",
                                                       cognitive::shape_text(prediction.shape()),
                                                       cognitive::shape_text(target.shape()));
        }

        const T eps = cognitive::properties::epsilon<T>();
        const tensor<T, D> p = prediction.clamp(eps, T{1} - eps);
        const tensor<T, D> one = tensor<T, D>::ones_like(target);
        const tensor<T, D> per_element = -(target * p.log() + (one - target) * (one - p).log());
        return detail::apply_reduction(per_element, how, "binary_cross_entropy");
    }

    /// Binary cross-entropy for raw scores (logits), using the numerically stable form.
    template<typename T, device::kind D = device::kind::cpu>
    tensor<T, D> binary_cross_entropy_with_logits(const tensor<T, D>& logits, const tensor<T, D>& target,
                                               reduction how = reduction::mean) {
        if (logits.shape() != target.shape()) {
            log::raise<log::code::loss_shape_mismatch>("binary_cross_entropy_with_logits()",
                                                       cognitive::shape_text(logits.shape()),
                                                       cognitive::shape_text(target.shape()));
        }

        // max(z, 0) = (z + |z|) / 2, so no separate max is needed.
        const tensor<T, D> abs_z = logits.abs();
        const tensor<T, D> relu_z = (logits + abs_z) * T{0.5};
        const tensor<T, D> softplus = ((-abs_z).exp() + T{1}).log();
        const tensor<T, D> per_element = relu_z - logits * target + softplus;
        return detail::apply_reduction(per_element, how, "binary_cross_entropy_with_logits");
    }
}