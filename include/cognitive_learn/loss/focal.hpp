#pragma once

/**
 * @file loss/focal.hpp
 * @brief Binary focal loss on logits: `focal(logits, target, reduction, gamma, alpha)`, t = 0 or 1.
 *
 * With m = (1 - 2t) z:   e = alpha_t * sigmoid(m)^gamma * softplus(m),
 * alpha_t = alpha for t = 1 and 1 - alpha for t = 0 (Lin et al., 2017).
 * sigmoid(m)^gamma is computed as exp(-gamma * softplus(-m)), finite for every logit and gamma >= 0.
 */

#include <cognitive/geometry/text.hpp>          // shape_text
#include <cognitive/log/report.hpp>             // log::raise
#include <cognitive/ops/unary_math.hpp>         // exp()
#include <cognitive_learn/activation/softplus.hpp>
#include <cognitive_learn/loss/pair_check.hpp>
#include <cognitive_learn/loss/reduction.hpp>

#include <cmath>

namespace cognitive::learn::loss {
    template<typename T, device::kind D = device::kind::cpu>
    tensor<T, D> focal(const tensor<T, D>& logits, const tensor<T, D>& target, reduction how = reduction::mean,
                       T gamma = T{2}, T alpha = T{0.25}) {
        if (logits.shape() != target.shape()) {
            log::raise<log::code::loss_shape_mismatch>("focal()", cognitive::shape_text(logits.shape()),
                                                       cognitive::shape_text(target.shape()));
        }
        if (!(gamma >= T{0}) || !std::isfinite(gamma)) {
            log::raise<log::code::regressor_option_range>("focal()", "gamma", "finite and 0 or greater", gamma);
        }
        if (!(alpha >= T{0} && alpha <= T{1})) {
            log::raise<log::code::regressor_option_range>("focal()", "alpha", "between 0 and 1", alpha);
        }
        detail::check_target_values(target, T{1}, T{0}, "1 or 0", "focal()");
        const tensor<T, D> goal = detail::guard_target(target, T{1}, T{0});
        const tensor<T, D> one = tensor<T, D>::ones_like(goal);
        const tensor<T, D> m = (one - goal * T{2}) * logits;
        const tensor<T, D> weight = goal * alpha + (one - goal) * (T{1} - alpha);
        const tensor<T, D> modulation = (activation::softplus(m * T{-1}) * (-gamma)).exp();
        return detail::apply_reduction(weight * modulation * activation::softplus(m), how, "focal");
    }
}
