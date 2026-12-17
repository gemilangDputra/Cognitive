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
    template<class T>
    class tanh : public module<tanh<T>, T> {
        public:
        tensor<T> forward(const tensor<T>& x) { return activation::tanh(x); }
        void collect_parameters(std::vector<tensor<T>*>&) {}
    };
}
