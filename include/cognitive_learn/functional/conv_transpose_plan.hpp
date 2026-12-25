#pragma once

#include <cognitive_learn/module.hpp>
#include <array>
#include <cstddef>
#include <string>
#include <string_view>
#include <cognitive_learn/functional/convolution.hpp>

/**
 * @file conv_transpose_plan.hpp
 * @brief Option and result types of functional/conv_transpose.hpp.
 */

namespace cognitive {
    template<std::size_t D>
    struct conv_transpose_options {
        static constexpr std::array<std::size_t, D> filled(std::size_t v) { return conv_options<D>::filled(v); }

        std::array<std::size_t, D> stride = filled(1);
        std::array<std::size_t, D> padding = filled(0);
        std::array<std::size_t, D> output_padding = filled(0);
        std::array<std::size_t, D> dilation = filled(1);
        std::size_t groups = 1;
    };
}
