#pragma once

/**
 * @file nn/layers/linear.hpp
 * @brief Fully connected layer: `y = W x + b`.
 *
 *     nn::linear<float> fc(784, 30);     // W {30, 784}, b {30, 1}
 *     auto y = fc(x);                    // x {784, batch} -> y {30, batch}
 *
 * Columns are samples. `W` is initialized with N(0, 1/in), `b` with zeros.
 */

#include <cognitive/log/report.hpp>          // log::raise
#include <cognitive_learn/nn/module.hpp>

#include <cmath>
#include <cstddef>
#include <vector>

namespace cognitive::learn::nn {
    template<class T>
    class linear : public module<linear<T>, T> {
        public:
        /// @param in  number of input features
        /// @param out number of output features
        linear(std::size_t in, std::size_t out)
            : in_(in),
              weight_(tensor<T>::randn({out, in}) * static_cast<T>(1.0 / std::sqrt(static_cast<double>(in)))),
              bias_(tensor<T>::zeros({out, 1})) {
            weight_.set_requires_grad(true);
            bias_.set_requires_grad(true);
        }

        /// `x` is {in, batch}; the result is {out, batch}.
        tensor<T> forward(const tensor<T>& x) {
            if (x.shape()[0] != in_) log::raise<log::code::linear_features>("linear::forward()", in_, x.shape()[0]);
            return weight_.matmul(x) + bias_;
        }

        /// Appends the weight, then the bias.
        void collect_parameters(std::vector<tensor<T>*>& out) {
            out.push_back(&weight_);
            out.push_back(&bias_);
        }

        private:
        std::size_t in_;
        tensor<T> weight_;
        tensor<T> bias_;
    };
}
