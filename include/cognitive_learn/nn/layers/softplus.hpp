#pragma once

/**
 * @file nn/layers/softplus.hpp
 * @brief Softplus, log(1 + e^x) as a layer. Stateless: it has no parameters.
 *
 *     nn::softplus<float>{}(x)       // same values and gradient as learn::activation::softplus
 */

#include <cognitive_learn/nn/module.hpp>
#include <cognitive_learn/activation/softplus.hpp>

namespace cognitive::learn::nn {
    template<class T, device::kind V = device::kind::cpu>
    class softplus : public stateless_module<softplus<T, V>, T, V> {
        public:
        tensor<T, V> forward(const tensor<T, V>& x) { return activation::softplus(x); }
    };
}
