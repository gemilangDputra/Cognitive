#pragma once

/**
 * @file nn/layers/transposed_conv.hpp
 * @brief Layers for transposed and pointwise convolution. Batch first.
 *
 *     nn::transposed_conv2d<float> up(16, 8, 3, 2, 1, 1);          // in, out, kernel, stride, padding, output_padding
 *     nn::pointwise_conv2d<float> pw(8, 16);                       // in, out
 *
 * Weights start as N(0, 1 / fan_in) and biases as zeros.
 */

#include <cognitive_learn/functional/transposed_conv.hpp>
#include <cognitive_learn/nn/module.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace cognitive::learn::nn {
    /// The weight and bias of the transposed and pointwise layers.
    template<class Derived, class T, device::kind V>
    class conv_parameters : public module<Derived, T, V> {
        public:
        void collect_parameters(std::vector<tensor<T, V>*>& out) { out.push_back(&weight_); out.push_back(&bias_); }

        protected:
        /// Weight {first, second, kernel...} ~ N(0, 1 / fan_in) and a zero bias of `channels` values.
        void init(std::size_t first, std::size_t second, std::size_t kernel, std::size_t dims, std::size_t fan_in,
                  std::size_t channels) {
            shape_t shape{first, second};
            shape.insert(shape.end(), dims, kernel);
            const auto k = static_cast<T>(1.0 / std::sqrt(static_cast<double>(std::max<std::size_t>(fan_in, 1))));
            weight_ = this->parameter(tensor<T>::randn(shape) * k);
            bias_ = this->parameter(tensor<T>::zeros({channels}));
        }

        tensor<T, V> weight_ = tensor<T, V>::zeros({0});
        tensor<T, V> bias_ = tensor<T, V>::zeros({0});
    };

    /// `N`-dimensional transposed convolution; use the `transposed_conv1d/2d/3d` names.
    template<std::size_t N, class T, backend::selector B, device::kind V>
    class transposed_conv_layer : public conv_parameters<transposed_conv_layer<N, T, B, V>, T, V> {
        public:
        transposed_conv_layer(std::size_t in, std::size_t out, std::size_t kernel, std::size_t stride = 1,
                              std::size_t padding = 0, std::size_t output_padding = 0, std::size_t dilation = 1,
                              std::size_t groups = 1)
            : options_(functional::detail::uniform_transpose_options<N>(stride, padding, output_padding, dilation, groups)) {
            if (groups == 0 || kernel == 0 || in % groups != 0 || out % groups != 0) {
                log::raise<log::code::conv_groups>(N == 1 ? "transposed_conv1d()" : N == 2 ? "transposed_conv2d()"
                                                   : "transposed_conv3d()", groups, in, out);
            }
            std::size_t fan_in = in / groups;
            for (std::size_t d = 0; d < N; ++d) fan_in *= kernel;
            this->init(in, out / groups, kernel, N, fan_in, out);
        }

        tensor<T, V> forward(const tensor<T, V>& x) {
            if constexpr (N == 1) return functional::transposed_conv1d<B>(x, this->weight_, this->bias_, options_);
            else if constexpr (N == 2) return functional::transposed_conv2d<B>(x, this->weight_, this->bias_, options_);
            else return functional::transposed_conv3d<B>(x, this->weight_, this->bias_, options_);
        }

        private:
        cognitive::conv_transpose_options<N> options_;
    };

    /// Convolution with a unit kernel (mixes channels only); use the `pointwise_conv1d/2d/3d` names.
    template<std::size_t N, class T, backend::selector B, device::kind V>
    class pointwise_conv_layer : public conv_parameters<pointwise_conv_layer<N, T, B, V>, T, V> {
        public:
        pointwise_conv_layer(std::size_t in, std::size_t out) { this->init(out, in, 1, N, in, out); }

        tensor<T, V> forward(const tensor<T, V>& x) {
            if constexpr (N == 1) return functional::pointwise_conv1d<B>(x, this->weight_, this->bias_);
            else if constexpr (N == 2) return functional::pointwise_conv2d<B>(x, this->weight_, this->bias_);
            else return functional::pointwise_conv3d<B>(x, this->weight_, this->bias_);
        }
    };

    template<class T, backend::selector B = backend::automatic, device::kind V = device::kind::cpu>
    using transposed_conv1d = transposed_conv_layer<1, T, B, V>;
    template<class T, backend::selector B = backend::automatic, device::kind V = device::kind::cpu>
    using transposed_conv2d = transposed_conv_layer<2, T, B, V>;
    template<class T, backend::selector B = backend::automatic, device::kind V = device::kind::cpu>
    using transposed_conv3d = transposed_conv_layer<3, T, B, V>;
    template<class T, backend::selector B = backend::automatic, device::kind V = device::kind::cpu>
    using pointwise_conv1d = pointwise_conv_layer<1, T, B, V>;
    template<class T, backend::selector B = backend::automatic, device::kind V = device::kind::cpu>
    using pointwise_conv2d = pointwise_conv_layer<2, T, B, V>;
    template<class T, backend::selector B = backend::automatic, device::kind V = device::kind::cpu>
    using pointwise_conv3d = pointwise_conv_layer<3, T, B, V>;
}
