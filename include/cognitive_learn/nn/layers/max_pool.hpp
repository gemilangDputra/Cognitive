#pragma once

/**
 * @file nn/layers/max_pool.hpp
 * @brief `nn::max_pool1d`, `max_pool2d`, `max_pool3d`: the layer form of `functional::max_pool*`. No parameters.
 *
 *     nn::max_pool2d<float> pool(2);          // kernel 2, stride 2
 *     nn::max_pool2d<float> p(3, 1, 1);       // kernel, stride, padding
 */

#include <cognitive_learn/functional/pool.hpp>
#include <cognitive_learn/nn/module.hpp>

#include <cstddef>
#include <vector>

namespace cognitive::learn::nn {
    /// `N`-dimensional max pooling; use the `max_pool1d/2d/3d` names.
    template<std::size_t N, class T, backend::selector B, device::kind V>
    class max_pool_layer : public stateless_module<max_pool_layer<N, T, B, V>, T, V> {
        public:
        explicit max_pool_layer(const cognitive::pool_options<N>& options) : options_(options) {}
        explicit max_pool_layer(std::size_t kernel, std::size_t stride = 0, std::size_t padding = 0,
                                std::size_t dilation = 1, bool ceil_mode = false)
            : options_(functional::detail::uniform_pool_options<N>(kernel, stride, padding, dilation, ceil_mode)) {}

        tensor<T, V> forward(const tensor<T, V>& x) {
            if constexpr (N == 1) return functional::max_pool1d<B>(x, options_);
            else if constexpr (N == 2) return functional::max_pool2d<B>(x, options_);
            else return functional::max_pool3d<B>(x, options_);
        }

        private:
        cognitive::pool_options<N> options_;
    };

    template<class T, backend::selector B = backend::automatic, device::kind V = device::kind::cpu>
    using max_pool1d = max_pool_layer<1, T, B, V>;
    template<class T, backend::selector B = backend::automatic, device::kind V = device::kind::cpu>
    using max_pool2d = max_pool_layer<2, T, B, V>;
    template<class T, backend::selector B = backend::automatic, device::kind V = device::kind::cpu>
    using max_pool3d = max_pool_layer<3, T, B, V>;
}
