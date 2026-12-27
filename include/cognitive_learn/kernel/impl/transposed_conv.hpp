#pragma once

#include <cstddef>
#include <vector>
#include <cognitive_learn/functional/conv_transpose.hpp>
#include <cognitive_learn/functional/conv.hpp>

/**
 * @file transposed_conv.hpp
 * @brief Implementation behind cognitive_learn/functional/transposed_conv.hpp: validation, kernel calls, autograd.
 */

namespace cognitive::learn::functional {
    namespace detail {
        template<std::size_t D>
        cognitive::conv_transpose_options<D> uniform_transpose_options(std::size_t stride, std::size_t padding,
                                                                       std::size_t output_padding,
                                                                       std::size_t dilation, std::size_t groups) {
            using O = cognitive::conv_transpose_options<D>;
            return O{O::filled(stride), O::filled(padding), O::filled(output_padding), O::filled(dilation), groups};
        }

        /// A {C_out, C_in} weight gets the unit kernel dimensions.
        template<std::size_t D, typename T, device::kind V>
        tensor<T, V> pointwise_weight(const tensor<T, V>& w) {
            if (w.ndim() != 2) {
                bool unit = w.ndim() == D + 2;
                for (std::size_t i = 2; unit && i < w.ndim(); ++i) unit = w.shape()[i] == 1;
                if (!unit) log::raise<log::code::transposed_conv_invalid>("pointwise_conv()", "the weight needs {C_out, C_in} or a unit kernel");
                return w;
            }
            std::vector<std::ptrdiff_t> spec(D + 2, 1);
            spec[0] = static_cast<std::ptrdiff_t>(w.shape()[0]);
            spec[1] = static_cast<std::ptrdiff_t>(w.shape()[1]);
            return w.copy().reshape(std::span<const std::ptrdiff_t>(spec));
        }
    }
}
