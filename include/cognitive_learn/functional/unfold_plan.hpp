#pragma once

#include <array>
#include <cstddef>
#include <cognitive_learn/module.hpp>

/**
 * @file unfold_plan.hpp
 * @brief Options of `unfold` / `fold`.
 */

namespace cognitive::learn::functional {
    template<std::size_t D>
    struct unfold_options {
        static constexpr std::array<std::size_t, D> filled(std::size_t v) {
            std::array<std::size_t, D> a{};
            for (auto& e : a) e = v;
            return a;
        }

        std::array<std::size_t, D> kernel = filled(1);
        std::array<std::size_t, D> stride = filled(1);
        std::array<std::size_t, D> padding = filled(0);
        std::array<std::size_t, D> dilation = filled(1);
    };
}
