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
    template<typename T>
    tensor<T> contrastive(const tensor<T>& x1, const tensor<T>& x2, const tensor<T>& target,
                          reduction how = reduction::mean, T margin = T{1}, std::ptrdiff_t dim = -1) {
        const std::ptrdiff_t d = detail::check_pair(x1, x2, target, dim, T{1}, T{0}, "1 or 0", "contrastive()");
        const T huge = std::numeric_limits<T>::max();
        const tensor<T> diff = x1 - x2;
        const tensor<T> squared = (diff * diff).sum(d);
        // sqrt has no gradient at 0, the clamp keeps it finite for identical pairs.
        const tensor<T> distance = cognitive::clamp(squared, T{1e-16}, huge).sqrt();

        const tensor<T> one = tensor<T>::ones_like(target);
        const tensor<T> short_by = cognitive::clamp(one * margin - distance, T{0}, huge);
        const tensor<T> per_sample = target * squared + (one - target) * short_by * short_by;
        return detail::apply_reduction(per_sample, how, "contrastive");
    }
}
