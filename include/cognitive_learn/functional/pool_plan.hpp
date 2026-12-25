#pragma once

#include <cognitive_learn/module.hpp>

/**
 * @file pool_plan.hpp
 * @brief Options and resolved sizes of a pooling call.
 */

#include <array>
#include <cstddef>

namespace cognitive {
    /**
     * @brief Options of `max_pool{1,2,3}d` and `avg_pool{1,2,3}d`, one value per spatial dimension.
     *
     * A stride of 0 means "the kernel size". `padding` is at most half the kernel. Padded cells never win a
     * max; `count_include_pad` says whether an average divides by the whole window or only the real cells.
     */
    template<std::size_t D>
    struct pool_options {
        static constexpr std::array<std::size_t, D> filled(std::size_t v) {
            std::array<std::size_t, D> a{};
            for (auto& e : a) e = v;
            return a;
        }

        std::array<std::size_t, D> kernel = filled(2);
        std::array<std::size_t, D> stride = filled(0);
        std::array<std::size_t, D> padding = filled(0);
        bool count_include_pad = true;
        /// Gap between the cells of a window; `max_pool` only (1 means adjacent).
        std::array<std::size_t, D> dilation = filled(1);
        /// Round the output length up. A last window that would start in the right padding is dropped.
        bool ceil_mode = false;
    };

    namespace detail {
        /// Sizes left-padded with ones to three spatial dimensions.
        struct pool_plan {
            std::size_t rank = 0, batch = 0, channels = 0;
            std::array<std::size_t, 3> in{1, 1, 1}, out{1, 1, 1}, kernel{1, 1, 1}, stride{1, 1, 1}, pad{0, 0, 0};
            std::array<std::size_t, 3> dil{1, 1, 1}, pad_right{0, 0, 0};   // pad_right also covers ceil_mode
            bool is_max = false;
            bool count_include_pad = true;
        };
    }
}
