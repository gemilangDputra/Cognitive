#pragma once

#include <cstddef>
#include <cognitive/backend/tags.hpp>
#include <cognitive_learn/functional/convolution.hpp>
#include <cognitive/tensor/core.hpp>
#include <cognitive_learn/module.hpp>

/**
 * @file conv.hpp
 * @brief Implementation behind cognitive_learn/functional/conv.hpp: validation, kernel calls, autograd.
 */

namespace cognitive::learn::functional {
    namespace detail {
        /// The options that say "this number in every spatial dimension".
        template<std::size_t D>
        cognitive::conv_options<D> uniform_conv_options(std::size_t stride, std::size_t padding, std::size_t dilation,
                                                        std::size_t groups) {
            cognitive::conv_options<D> opt;
            opt.stride = cognitive::conv_options<D>::filled(stride);
            opt.padding = cognitive::conv_options<D>::filled(padding);
            opt.dilation = cognitive::conv_options<D>::filled(dilation);
            opt.groups = groups;
            return opt;
        }
    }
}
