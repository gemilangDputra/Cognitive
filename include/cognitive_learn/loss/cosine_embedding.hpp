#pragma once

/**
 * @file loss/cosine_embedding.hpp
 * @brief Cosine embedding loss: `cosine_embedding(x1, x2, target, reduction, margin, dim)`.
 *
 *     target  1:  e = 1 - cos(x1, x2)              pull the pair together
 *     target -1:  e = max(0, cos(x1, x2) - margin)  push the pair apart
 *
 * `target` has the shape of `x1` without dimension `dim`. A zero vector has cosine 0.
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
    tensor<T, D> cosine_embedding(const tensor<T, D>& x1, const tensor<T, D>& x2, const tensor<T, D>& target,
                               reduction how = reduction::mean, T margin = T{0}, std::ptrdiff_t dim = -1) {
        const std::ptrdiff_t d = detail::check_pair(x1, x2, target, dim, T{1}, T{-1}, "1 or -1", "cosine_embedding()");
        const tensor<T, D> goal = detail::guard_target(target, T{1}, T{-1});
        const T tiny = T{1e-16};
        const T huge = std::numeric_limits<T>::max();
        const tensor<T, D> norm1 = (x1 * x1).sum(d).clamp(tiny, huge).sqrt();
        const tensor<T, D> norm2 = (x2 * x2).sum(d).clamp(tiny, huge).sqrt();
        const tensor<T, D> cosine = (x1 * x2).sum(d) / (norm1 * norm2);

        const tensor<T, D> one = tensor<T, D>::ones_like(goal);
        const tensor<T, D> similar = (one + goal) * T{0.5};        // 1 where target is 1, else 0
        const tensor<T, D> apart = (cosine - one * margin).clamp(T{0}, huge);
        const tensor<T, D> per_sample = similar * (one - cosine) + (one - similar) * apart;
        return detail::apply_reduction(per_sample, how, "cosine_embedding");
    }
}
