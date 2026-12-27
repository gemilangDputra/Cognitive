#pragma once

/**
 * @file loss/sparse_categorical_cross_entropy.hpp
 * @brief Cross-entropy from logits with class indices as targets.
 *
 * `logits` has the classes in dimension `dim`. `target` has the shape of `logits` without that dimension
 * and holds one class index per sample (any element type; the values must be whole numbers).
 * The result and gradient are those of `categorical_cross_entropy_with_logits` with one-hot targets.
 */

#include <cstddef>

#include <cognitive/geometry/text.hpp>          // shape_text
#include <cognitive/log/report.hpp>         // log::raise
#include <cognitive/geometry/validate.hpp>     // shape::normalize_dim
#include <cognitive/tensor/tensor.hpp>
#include <cognitive_learn/loss/categorical_cross_entropy.hpp>
#include <cognitive_learn/loss/one_hot.hpp>

namespace cognitive::learn::loss {
    template<typename T, typename I, device::kind D = device::kind::cpu>
    tensor<T, D> sparse_categorical_cross_entropy_with_logits(const tensor<T, D>& logits, const tensor<I, D>& target,
                                                           reduction how = reduction::mean, std::ptrdiff_t dim = -1) {
        constexpr const char* where = "sparse_categorical_cross_entropy_with_logits()";
        const std::size_t d = shape::normalize_dim(dim, logits.ndim(), where);
        const shape_t& full = logits.shape();
        const tensor<T, D> one_hot = detail::one_hot_targets<T>(full, target, d, where);
        return categorical_cross_entropy_with_logits(logits, one_hot, how, dim);

    }
}
