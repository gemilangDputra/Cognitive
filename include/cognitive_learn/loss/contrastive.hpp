#pragma once

/**
 * @file loss/contrastive.hpp
 * @brief Contrastive loss on pairs of embeddings: `contrastive(x1, x2, target, reduction, margin, dim)`.
 *
 * With d the Euclidean distance between x1 and x2:
 *     target 1 (similar):     e = d^2
 *     target 0 (dissimilar):  e = max(0, margin - d)^2
 *
 * The original paper (Hadsell et al., 2006) uses the opposite labels and an extra factor 1/2.
 * `target` has the shape of `x1` without dimension `dim`.
 */

#include <cognitive/geometry/text.hpp>          // shape_text
#include <cognitive/log/report.hpp>             // log::raise
#include <cognitive/geometry/validate.hpp>      // shape::normalize_dim
#include <cognitive/ops/clamp.hpp>
#include <cognitive/ops/reduce.hpp>
#include <cognitive/ops/unary_math.hpp>         // sqrt()
#include <cognitive_learn/loss/pair_check.hpp>
#include <limits>
#include <cognitive_learn/loss/reduction.hpp>
#include <cognitive_learn/module.hpp>

namespace cognitive::learn::loss {
    template<typename T, device::kind D = device::kind::cpu>
    tensor<T, D> contrastive(const tensor<T, D>& x1, const tensor<T, D>& x2, const tensor<T, D>& target,
                          reduction how = reduction::mean, T margin = T{1}, std::ptrdiff_t dim = -1) {
        const std::ptrdiff_t d = detail::check_pair(x1, x2, target, dim, T{1}, T{0}, "1 or 0", "contrastive()");
        const tensor<T, D> goal = detail::guard_target(target, T{1}, T{0});
        const T huge = std::numeric_limits<T>::max();
        const tensor<T, D> diff = x1 - x2;
        const tensor<T, D> squared = (diff * diff).sum(d);
        // sqrt has no gradient at 0, the clamp keeps it finite for identical pairs.
        const tensor<T, D> distance = squared.clamp(T{1e-16}, huge).sqrt();

        const tensor<T, D> one = tensor<T, D>::ones_like(goal);
        const tensor<T, D> short_by = (one * margin - distance).clamp(T{0}, huge);
        const tensor<T, D> per_sample = goal * squared + (one - goal) * short_by * short_by;
        return detail::apply_reduction(per_sample, how, "contrastive");
    }
}
