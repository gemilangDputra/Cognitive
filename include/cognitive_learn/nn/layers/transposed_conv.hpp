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
    namespace detail {
        template<class T>
        tensor<T> conv_weight(std::size_t first, std::size_t second, std::size_t kernel, std::size_t dims,
                              std::size_t fan_in) {
            shape_t shape{first, second};
            for (std::size_t d = 0; d < dims; ++d) shape.push_back(kernel);
            tensor<T> w = tensor<T>::randn(shape) * static_cast<T>(1.0 / std::sqrt(static_cast<double>(std::max<std::size_t>(fan_in, 1))));
            w.set_requires_grad(true);
            return w;
        }
        template<class T>
        tensor<T> conv_bias(std::size_t channels) {
            tensor<T> b = tensor<T>::zeros({channels});
            b.set_requires_grad(true);
            return b;
        }
        constexpr std::size_t power(std::size_t k, std::size_t d) { return d == 0 ? 1 : k * power(k, d - 1); }
    }

    template<class T, backend::selector B = backend::automatic>
    class transposed_conv1d : public module<transposed_conv1d<T, B>, T> {
        public:
        transposed_conv1d(std::size_t in, std::size_t out, std::size_t kernel, std::size_t stride = 1,
                          std::size_t padding = 0, std::size_t output_padding = 0, std::size_t dilation = 1,
                          std::size_t groups = 1)
            : options_(functional::detail::uniform_transpose_options<1>(stride, padding, output_padding, dilation, groups)) {
            if (groups == 0 || kernel == 0 || in % groups != 0 || out % groups != 0) {
                log::raise<log::code::conv_groups>("transposed_conv1d()", groups, in, out);
            }
            const std::size_t fan_in = in / groups * detail::power(kernel, 1);
            weight_ = detail::conv_weight<T>(in, out / groups, kernel, 1, fan_in);
            bias_ = detail::conv_bias<T>(out);
        }

        tensor<T> forward(const tensor<T>& x) { return functional::transposed_conv1d<B>(x, weight_, bias_, options_); }
        void collect_parameters(std::vector<tensor<T>*>& out) { out.push_back(&weight_); out.push_back(&bias_); }

        private:
        cognitive::conv_transpose_options<1> options_;
        tensor<T> weight_ = tensor<T>::zeros({0});
        tensor<T> bias_ = tensor<T>::zeros({0});
    };

    /// Convolution with a unit kernel: mixes channels only.
    template<class T, backend::selector B = backend::automatic>
    class pointwise_conv1d : public module<pointwise_conv1d<T, B>, T> {
        public:
        pointwise_conv1d(std::size_t in, std::size_t out)
            : weight_(detail::conv_weight<T>(out, in, 1, 1, in)), bias_(detail::conv_bias<T>(out)) {}

        tensor<T> forward(const tensor<T>& x) { return functional::pointwise_conv1d<B>(x, weight_, bias_); }
        void collect_parameters(std::vector<tensor<T>*>& out) { out.push_back(&weight_); out.push_back(&bias_); }

        private:
        tensor<T> weight_;
        tensor<T> bias_;
    };

    template<class T, backend::selector B = backend::automatic>
    class transposed_conv2d : public module<transposed_conv2d<T, B>, T> {
        public:
        transposed_conv2d(std::size_t in, std::size_t out, std::size_t kernel, std::size_t stride = 1,
                          std::size_t padding = 0, std::size_t output_padding = 0, std::size_t dilation = 1,
                          std::size_t groups = 1)
            : options_(functional::detail::uniform_transpose_options<2>(stride, padding, output_padding, dilation, groups)) {
            if (groups == 0 || kernel == 0 || in % groups != 0 || out % groups != 0) {
                log::raise<log::code::conv_groups>("transposed_conv2d()", groups, in, out);
            }
            const std::size_t fan_in = in / groups * detail::power(kernel, 2);
            weight_ = detail::conv_weight<T>(in, out / groups, kernel, 2, fan_in);
            bias_ = detail::conv_bias<T>(out);
        }

        tensor<T> forward(const tensor<T>& x) { return functional::transposed_conv2d<B>(x, weight_, bias_, options_); }
        void collect_parameters(std::vector<tensor<T>*>& out) { out.push_back(&weight_); out.push_back(&bias_); }

        private:
        cognitive::conv_transpose_options<2> options_;
        tensor<T> weight_ = tensor<T>::zeros({0});
        tensor<T> bias_ = tensor<T>::zeros({0});
    };

    /// Convolution with a unit kernel: mixes channels only.
    template<class T, backend::selector B = backend::automatic>
    class pointwise_conv2d : public module<pointwise_conv2d<T, B>, T> {
        public:
        pointwise_conv2d(std::size_t in, std::size_t out)
            : weight_(detail::conv_weight<T>(out, in, 1, 2, in)), bias_(detail::conv_bias<T>(out)) {}

        tensor<T> forward(const tensor<T>& x) { return functional::pointwise_conv2d<B>(x, weight_, bias_); }
        void collect_parameters(std::vector<tensor<T>*>& out) { out.push_back(&weight_); out.push_back(&bias_); }

        private:
        tensor<T> weight_;
        tensor<T> bias_;
    };

    template<class T, backend::selector B = backend::automatic>
    class transposed_conv3d : public module<transposed_conv3d<T, B>, T> {
        public:
        transposed_conv3d(std::size_t in, std::size_t out, std::size_t kernel, std::size_t stride = 1,
                          std::size_t padding = 0, std::size_t output_padding = 0, std::size_t dilation = 1,
                          std::size_t groups = 1)
            : options_(functional::detail::uniform_transpose_options<3>(stride, padding, output_padding, dilation, groups)) {
            if (groups == 0 || kernel == 0 || in % groups != 0 || out % groups != 0) {
                log::raise<log::code::conv_groups>("transposed_conv3d()", groups, in, out);
            }
            const std::size_t fan_in = in / groups * detail::power(kernel, 3);
            weight_ = detail::conv_weight<T>(in, out / groups, kernel, 3, fan_in);
            bias_ = detail::conv_bias<T>(out);
        }

        tensor<T> forward(const tensor<T>& x) { return functional::transposed_conv3d<B>(x, weight_, bias_, options_); }
        void collect_parameters(std::vector<tensor<T>*>& out) { out.push_back(&weight_); out.push_back(&bias_); }

        private:
        cognitive::conv_transpose_options<3> options_;
        tensor<T> weight_ = tensor<T>::zeros({0});
        tensor<T> bias_ = tensor<T>::zeros({0});
    };

    /// Convolution with a unit kernel: mixes channels only.
    template<class T, backend::selector B = backend::automatic>
    class pointwise_conv3d : public module<pointwise_conv3d<T, B>, T> {
        public:
        pointwise_conv3d(std::size_t in, std::size_t out)
            : weight_(detail::conv_weight<T>(out, in, 1, 3, in)), bias_(detail::conv_bias<T>(out)) {}

        tensor<T> forward(const tensor<T>& x) { return functional::pointwise_conv3d<B>(x, weight_, bias_); }
        void collect_parameters(std::vector<tensor<T>*>& out) { out.push_back(&weight_); out.push_back(&bias_); }

        private:
        tensor<T> weight_;
        tensor<T> bias_;
    };
}
