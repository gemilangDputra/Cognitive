#pragma once

/**
 * @file nn/layers/relu.hpp
 * @brief Rectified linear unit, max(x, 0) as a layer. Stateless: it has no parameters.
 *
 *     nn::relu<float>{}(x)       // same values and gradient as learn::activation::relu
 */

#include <cognitive_learn/nn/module.hpp>
#include <cognitive_learn/activation/relu.hpp>

#include <vector>

namespace cognitive::learn::nn {
    template<class T, device::kind V = device::kind::cpu>
    class relu : public stateless_module<relu<T, V>, T, V> {
        public:
        tensor<T, V> forward(const tensor<T, V>& x) { return activation::relu(x); }
    };
}
