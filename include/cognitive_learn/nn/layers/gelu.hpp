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
    template<class T>
    class gelu : public module<gelu<T>, T> {
        public:
        tensor<T> forward(const tensor<T>& x) { return activation::gelu(x); }
        void collect_parameters(std::vector<tensor<T>*>&) {}
    };
}
