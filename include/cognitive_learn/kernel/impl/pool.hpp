#pragma once

#include <cstddef>
#include <cognitive/geometry/text.hpp>
#include <cognitive/log/report.hpp>
#include <cognitive_learn/functional/pooling.hpp>
#include <cognitive/ops/reduce.hpp>
#include <cognitive_learn/module.hpp>

/**
 * @file pool.hpp
 * @brief Implementation behind cognitive_learn/functional/pool.hpp: validation, kernel calls, autograd.
 */

namespace cognitive::learn::functional {
    namespace detail {
        template<std::size_t D>
        cognitive::pool_options<D> uniform_pool_options(std::size_t kernel, std::size_t stride, std::size_t padding,
                                                        std::size_t dilation, bool ceil_mode,
                                                        bool count_include_pad = true) {
            using O = cognitive::pool_options<D>;
            return O{O::filled(kernel), O::filled(stride), O::filled(padding), count_include_pad,
                     O::filled(dilation), ceil_mode};
        }
    }
}
