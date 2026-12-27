#pragma once

/**
 * @file nn/layers/gelu.hpp
 * @brief Gaussian error linear unit (exact erf form) as a layer. Stateless: it has no parameters.
 *
 *     nn::gelu<float>{}(x)       // same values and gradient as learn::activation::gelu
 */

#include <cognitive_learn/nn/module.hpp>
#include <cognitive_learn/activation/gelu.hpp>

#include <vector>

namespace cognitive::learn::nn {
    template<class T, device::kind V = device::kind::cpu>
    class gelu : public stateless_module<gelu<T, V>, T, V> {
        public:
        tensor<T, V> forward(const tensor<T, V>& x) { return activation::gelu(x); }
    };
}
