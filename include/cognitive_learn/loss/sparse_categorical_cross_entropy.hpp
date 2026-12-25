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
#include <cstdint>
#include <vector>

#include <cognitive/geometry/text.hpp>          // shape_text
#include <cognitive/log/report.hpp>         // log::raise
#include <cognitive/geometry/validate.hpp>     // shape::normalize_dim
#include <cognitive/tensor/tensor.hpp>
#include <cognitive_learn/loss/categorical_cross_entropy.hpp>
#include <cognitive_learn/text/token_id.hpp>   // read_flat, whole_to_id

namespace cognitive::learn::loss {
    template<typename T, typename I>
    tensor<T> sparse_categorical_cross_entropy_with_logits(const tensor<T>& logits, const tensor<I>& target,
                                                           reduction how = reduction::mean, std::ptrdiff_t dim = -1) {
        constexpr const char* where = "sparse_categorical_cross_entropy_with_logits()";
        const std::size_t d = shape::normalize_dim(dim, logits.ndim(), where);
        const shape_t& full = logits.shape();

        shape_t expected;
        std::size_t outer = 1;
        std::size_t inner = 1;
        for (std::size_t i = 0; i < full.size(); ++i) {
            if (i == d) continue;
            expected.push_back(full[i]);
            (i < d ? outer : inner) *= full[i];
        }
        if (target.shape() != expected) {
            log::raise<log::code::loss_shape_mismatch>(where, cognitive::shape_text(expected),
                                                       cognitive::shape_text(target.shape()));
        }

        const std::size_t classes = full[d];
        const std::vector<I> indices = text::read_flat(target);
        std::vector<T> one_hot(logits.size(), T{0});
        for (std::size_t o = 0; o < outer; ++o) {
            for (std::size_t i = 0; i < inner; ++i) {
                const I value = indices[o * inner + i];
                const auto index = text::whole_to_id(value);
                if (!index) log::raise<log::code::class_index_value>(where, value);
                if (*index < 0 || static_cast<std::uint64_t>(*index) >= classes) {
                    log::raise<log::code::class_index_range>(where, *index, classes);
                }
                one_hot[(o * classes + static_cast<std::size_t>(*index)) * inner + i] = T{1};
            }
        }
        return categorical_cross_entropy_with_logits(logits, tensor<T>::from_flat(full, one_hot), how, dim);
    }
}
