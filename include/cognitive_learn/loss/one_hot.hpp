#pragma once

/**
 * @file loss/one_hot.hpp
 * @brief Turns class indices into one-hot targets, shared by the losses that take indices.
 */

#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <vector>

#include <cognitive/geometry/text.hpp>          // shape_text
#include <cognitive/log/report.hpp>             // log::raise
#include <cognitive/tensor/tensor.hpp>
#include <cognitive_learn/device_checks.hpp>
#include <cognitive_learn/loss/host_values.hpp>
#include <cognitive_learn/module.hpp>
#include <cognitive_learn/text/token_id.hpp>    // whole_to_id

namespace cognitive::learn::loss::detail {
    /// `full` is the shape of the scores, `d` their class dimension, `target` has `full` without `d`.
    template<typename T, typename I, device::kind D = device::kind::cpu>
    tensor<T, D> one_hot_targets(const shape_t& full, const tensor<I, D>& target, std::size_t d, const char* where) {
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
        if constexpr (D != device::kind::cpu) {
            if (size != 0) {
                // Compared in a wide type, so a narrow `I` does not limit the number of classes.
                using wide = std::conditional_t<std::is_integral_v<I>, std::int64_t, I>;
                std::vector<std::ptrdiff_t> along(full.size(), 1);
                along[d] = static_cast<std::ptrdiff_t>(classes);
                const auto ids = tensor<wide, D>::arange(static_cast<wide>(classes)).reshape(std::span<const std::ptrdiff_t>(along));
                const auto wanted = target.detach().template astype<wide>().unsqueeze(static_cast<std::ptrdiff_t>(d));
                const tensor<T, D> hot = (ids == wanted).template astype<T>();
                // 1 for a valid index, 0 otherwise.
                const tensor<T, D> found = hot.sum(static_cast<std::ptrdiff_t>(d), true);
                if constexpr (!cognitive::learn::config::device_checks) {
                    return hot / found;   // 0 / 0: an invalid index gives NaN
                } else {
                    if ((found == T{1}).all()) return hot;
                    // Something is invalid: the host loop below names it.
                }
            }
        }
        const std::vector<I> indices = host_values(target);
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
        return tensor<T>::from_flat(full, one_hot).template to<D>();
    }
}
