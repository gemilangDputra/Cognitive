#pragma once

/**
 * @file nn/layers/linear.hpp
 * @brief Fully connected layer: `y = W x + b` (columns) or `y = x Wᵀ + b` (batch first).
 *
 *     nn::linear<float> fc(784, 30);     // W {30, 784}, b {30, 1}
 *     auto y = fc(x);                    // x {784, batch} -> y {30, batch}
 *
 *     nn::linear<float> g(784, 30, nn::batch_layout::batch_first);   // W {30, 784}, b {30}
 *     auto z = g(x);                     // x {batch, 784} -> z {batch, 30}
 *
 * The default layout is `columns`: samples are columns. With `batch_first` the samples are rows, which
 * is how the convolution layers hand their output on (after `nn::flatten`). The weight is {out, in}
 * in both; the bias is {out, 1} for `columns` and {out} for `batch_first`.
 * `W` is initialized with N(0, 1/in), `b` with zeros.
 */

#include <cognitive/log/report.hpp>          // log::raise
#include <cognitive_learn/nn/layout.hpp>
#include <cognitive_learn/nn/module.hpp>

#include <cmath>
#include <cstddef>
#include <vector>

namespace cognitive::learn::nn {
    template<class T, device::kind V = device::kind::cpu>
    class linear : public module<linear<T, V>, T, V> {
        public:
        /// @param in     number of input features
        /// @param out    number of output features
        /// @param layout `columns` (input {in, batch}) or `batch_first` (input {batch, in})
        linear(std::size_t in, std::size_t out, batch_layout layout = batch_layout::columns)
            : in_(in),
              layout_(layout),
              weight_(this->parameter(tensor<T>::randn({out, in})
                                      * static_cast<T>(1.0 / std::sqrt(static_cast<double>(in))))),
              bias_(this->parameter(layout == batch_layout::columns ? tensor<T>::zeros({out, 1})
                                                                    : tensor<T>::zeros({out}))) {}

        /// `columns`: `x` is {in, batch}, the result {out, batch}.
        /// `batch_first`: `x` is {batch, in} (or {in}), the result {batch, out} (or {out}).
        tensor<T, V> forward(const tensor<T, V>& x) {
            if (layout_ == batch_layout::columns) {
                if (x.shape()[0] != in_) log::raise<log::code::linear_features>("linear::forward()", in_, x.shape()[0]);
                return weight_.matmul(x) + bias_;
            }
            if (x.ndim() == 0 || x.shape().back() != in_) {
                log::raise<log::code::linear_features>("linear::forward()", in_, x.ndim() == 0 ? std::size_t{0} : x.shape().back());
            }
            return x.matmul(weight_.transpose(0, 1)) + bias_;
        }

        /// Appends the weight, then the bias.
        void collect_parameters(std::vector<tensor<T, V>*>& out) {
            out.push_back(&weight_);
            out.push_back(&bias_);
        }

        /// The layout this layer was built for.
        batch_layout layout() const noexcept { return layout_; }

        private:
        std::size_t in_;
        batch_layout layout_;
        tensor<T, V> weight_;
        tensor<T, V> bias_;
    };
}
