#pragma once

/**
 * @file nn/layers/sigmoid.hpp
 * @brief Logistic sigmoid, 1 / (1 + e^-x) as a layer. Stateless: it has no parameters.
 *
 *     nn::sigmoid<float>{}(x)       // same values and gradient as learn::activation::sigmoid
 */

#include <cognitive_learn/nn/module.hpp>
#include <cognitive_learn/activation/sigmoid.hpp>

#include <vector>

namespace cognitive::learn::nn {
    template<class T>
    class sigmoid : public module<sigmoid<T>, T> {
        public:
        tensor<T> forward(const tensor<T>& x) { return activation::sigmoid(x); }
        void collect_parameters(std::vector<tensor<T>*>&) {}
    };
}
