#pragma once

/**
 * @file nn/layers/tanh.hpp
 * @brief Hyperbolic tangent as a layer. Stateless: it has no parameters.
 *
 *     nn::tanh<float>{}(x)       // same values and gradient as learn::activation::tanh
 */

#include <cognitive_learn/nn/module.hpp>
#include <cognitive_learn/activation/tanh.hpp>

#include <vector>

namespace cognitive::learn::nn {
    template<class T, device::kind V = device::kind::cpu>
    class tanh : public stateless_module<tanh<T, V>, T, V> {
        public:
        tensor<T, V> forward(const tensor<T, V>& x) { return activation::tanh(x); }
    };
}
