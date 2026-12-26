#pragma once

/**
 * @file loss/one_hot.hpp
 * @brief Turns class indices into one-hot targets, shared by the losses that take indices.
 */

#include <cstddef>
#include <cstdint>
#include <vector>

#include <cognitive/geometry/text.hpp>          // shape_text
#include <cognitive/log/report.hpp>             // log::raise
#include <cognitive/tensor/tensor.hpp>
#include <cognitive_learn/module.hpp>
#include <cognitive_learn/text/token_id.hpp>    // read_flat, whole_to_id

namespace cognitive::learn::loss::detail {
    /// `full` is the shape of the scores, `d` their class dimension, `target` has `full` without `d`.
    template<typename T, typename I>
    tensor<T> one_hot_targets(const shape_t& full, const tensor<I>& target, std::size_t d, const char* where) {
        shape_t expected;
        std::size_t outer = 1;
        std::size_t inner = 1;
        std::size_t size = 1;
        for (std::size_t i = 0; i < full.size(); ++i) {
            size *= full[i];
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
        std::vector<T> one_hot(size, T{0});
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
        return tensor<T>::from_flat(full, one_hot);
    }
}
