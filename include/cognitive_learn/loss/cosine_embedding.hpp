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
    template<typename T>
    tensor<T> cosine_embedding(const tensor<T>& x1, const tensor<T>& x2, const tensor<T>& target,
                               reduction how = reduction::mean, T margin = T{0}, std::ptrdiff_t dim = -1) {
        const std::ptrdiff_t d = detail::check_pair(x1, x2, target, dim, T{1}, T{-1}, "1 or -1", "cosine_embedding()");
        const T tiny = T{1e-16};
        const T huge = std::numeric_limits<T>::max();
        const tensor<T> norm1 = cognitive::clamp((x1 * x1).sum(d), tiny, huge).sqrt();
        const tensor<T> norm2 = cognitive::clamp((x2 * x2).sum(d), tiny, huge).sqrt();
        const tensor<T> cosine = (x1 * x2).sum(d) / (norm1 * norm2);

        const tensor<T> one = tensor<T>::ones_like(target);
        const tensor<T> similar = (one + target) * T{0.5};        // 1 where target is 1, else 0
        const tensor<T> apart = cognitive::clamp(cosine - one * margin, T{0}, huge);
        const tensor<T> per_sample = similar * (one - cosine) + (one - similar) * apart;
        return detail::apply_reduction(per_sample, how, "cosine_embedding");
    }
}
