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
    template<class T>
    class relu : public module<relu<T>, T> {
        public:
        tensor<T> forward(const tensor<T>& x) { return activation::relu(x); }
        void collect_parameters(std::vector<tensor<T>*>&) {}
    };
}
