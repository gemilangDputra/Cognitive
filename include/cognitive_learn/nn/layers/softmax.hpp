#pragma once

/**
 * @file nn/layers/softmax.hpp
 * @brief Softmax along one dimension, so the outputs are positive and sum to 1.
 *
 *     nn::softmax<float> sm;        // dim -1 (the last one)
 *     nn::softmax<float> sm2(1);    // along dimension 1
 *
 * For a classifier with columns as samples ({classes, batch}), use dim 0.
 * Stateless: it has no parameters.
 */

#include <cognitive_learn/nn/module.hpp>
#include <cognitive_learn/activation/softmax.hpp>

#include <cstddef>
#include <vector>

namespace cognitive::learn::nn {
    template<class T>
    class softmax : public module<softmax<T>, T> {
        public:
        /// @param dim dimension to normalize over; negative counts from the end.
        explicit softmax(std::ptrdiff_t dim = -1) : dim_(dim) {}

        tensor<T> forward(const tensor<T>& x) { return activation::softmax(x, dim_); }
        void collect_parameters(std::vector<tensor<T>*>&) {}

        private:
        std::ptrdiff_t dim_;
    };
}
