#pragma once

/**
 * @file functional/pool.hpp
 * @brief `functional::max_pool{1,2,3}d`, `avg_pool{1,2,3}d` and `global_avg_pool`.
 *
 *     auto y = F::max_pool2d(x, 2);                   // kernel 2, stride 2
 *     auto y = F::avg_pool2d(x, 3, 1, 1);             // kernel, stride, padding (then ceil_mode, count_include_pad)
 *     auto y = F::max_pool2d(x, 3, 2, 1, 2, true);    // kernel, stride, padding, dilation, ceil_mode
 *     auto y = F::global_avg_pool(x);                 // {N, C, spatial...} -> {N, C}
 *
 * See functional/pooling.hpp for shapes, padding and backends.
 */

#include <cstddef>

#include <cognitive/geometry/text.hpp>
#include <cognitive/log/report.hpp>
#include <cognitive_learn/functional/pooling.hpp>
#include <cognitive/ops/reduce.hpp>
#include <cognitive_learn/module.hpp>
#include <cognitive_learn/kernel/impl/pool.hpp>
#include <cognitive_learn/kernel/opencl/pool.hpp>

namespace cognitive::learn::functional {

#define COGNITIVE_LEARN_POOL_OPTIONS(NAME, D)                                                                \
    template<backend::selector B = backend::automatic, typename T, device::kind V = device::kind::cpu>                                           \
    tensor<T, V> NAME(const tensor<T, V>& x, const cognitive::pool_options<D>& options) {                          \
        return cognitive::NAME<B>(x, options);                                                               \
    }
#define COGNITIVE_LEARN_MAX_POOL(NAME, D)                                                                    \
    COGNITIVE_LEARN_POOL_OPTIONS(NAME, D)                                                                    \
    template<backend::selector B = backend::automatic, typename T, device::kind V = device::kind::cpu>                                           \
    tensor<T, V> NAME(const tensor<T, V>& x, std::size_t kernel, std::size_t stride = 0, std::size_t padding = 0,  \
                   std::size_t dilation = 1, bool ceil_mode = false) {                                       \
        return cognitive::NAME<B>(x, detail::uniform_pool_options<D>(kernel, stride, padding, dilation, ceil_mode)); \
    }
#define COGNITIVE_LEARN_AVG_POOL(NAME, D)                                                                    \
    COGNITIVE_LEARN_POOL_OPTIONS(NAME, D)                                                                    \
    template<backend::selector B = backend::automatic, typename T, device::kind V = device::kind::cpu>                                           \
    tensor<T, V> NAME(const tensor<T, V>& x, std::size_t kernel, std::size_t stride = 0, std::size_t padding = 0,  \
                   bool ceil_mode = false, bool count_include_pad = true) {                                  \
        return cognitive::NAME<B>(x, detail::uniform_pool_options<D>(kernel, stride, padding, 1, ceil_mode,  \
                                                                     count_include_pad));                    \
    }
    COGNITIVE_LEARN_MAX_POOL(max_pool1d, 1)
    COGNITIVE_LEARN_MAX_POOL(max_pool2d, 2)
    COGNITIVE_LEARN_MAX_POOL(max_pool3d, 3)
    COGNITIVE_LEARN_AVG_POOL(avg_pool1d, 1)
    COGNITIVE_LEARN_AVG_POOL(avg_pool2d, 2)
    COGNITIVE_LEARN_AVG_POOL(avg_pool3d, 3)
#undef COGNITIVE_LEARN_AVG_POOL
#undef COGNITIVE_LEARN_MAX_POOL
#undef COGNITIVE_LEARN_POOL_OPTIONS

    /// Mean over every spatial dimension of {N, C, spatial...}: {N, C}, or {N, C, 1...} with `keepdim`.
    template<typename T, device::kind V = device::kind::cpu>
    tensor<T, V> global_avg_pool(const tensor<T, V>& x, bool keepdim = false) {
        if (x.ndim() < 3) log::raise<log::code::pool_input_rank>("global_avg_pool()", 3, 5, x.ndim());
        const auto n = static_cast<std::ptrdiff_t>(x.shape()[0]);
        const auto c = static_cast<std::ptrdiff_t>(x.shape()[1]);
        std::size_t count = 1;
        for (std::size_t i = 2; i < x.ndim(); ++i) count *= x.shape()[i];
        const tensor<T, V> flat = x.copy().reshape({n, c, static_cast<std::ptrdiff_t>(count)});
        const tensor<T, V> mean = flat.sum(2) * (T{1} / static_cast<T>(count));
        if (!keepdim) return mean;
        std::vector<std::ptrdiff_t> spec(x.ndim(), 1);
        spec[0] = n;
        spec[1] = c;
        return mean.reshape(std::span<const std::ptrdiff_t>(spec));
    }
}
