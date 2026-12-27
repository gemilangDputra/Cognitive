#pragma once

/**
 * @file nn/layers/conv_nd.hpp
 * @brief Two- and three-dimensional convolution layers (`nn::conv2d`, `nn::conv3d`).
 *
 *     nn::conv2d<float> c(3, 16, 3);                         // 3 -> 16 channels, 3x3 kernel
 *     nn::conv2d<float> d(16, 32, 3, 2, 1);                  // stride 2, padding 1 (same value in every dimension)
 *     nn::conv2d<float> e(16, 32, {3, 5}, {1, 2}, {1, 2});   // per dimension: {height, width}
 *     nn::conv2d<float> f(32, 32, 3, 1, 1, 1, 32);           // dilation 1, groups 32: depthwise
 *     auto y = c(x);                                         // x {N, 3, H, W} or {3, H, W}
 *
 * The weight has shape {out_channels, in_channels / groups, kernel...} and the bias {out_channels}: exactly
 * what `cognitive::conv2d` / `conv3d` take, so a layer is a thin owner of the two parameters around the
 * function `functional::conv2d` (functional/conv.hpp), which calls that op (functional/convolution.hpp). The op picks oneDNN,
 * BLAS or the native kernel, and its autograd trains the layer.
 *
 * Backend selector: the second template argument names the backend, the same selectors as
 * `cognitive::conv2d<backend::onednn>(x, w, b)`. It is `backend::automatic` by default (oneDNN, then BLAS, then
 * native, whichever is compiled in, enabled and big enough). A named backend is strict, for the forward pass and
 * for both gradients: it reports an error instead of running somewhere else.
 *
 *     nn::conv2d<float, backend::native> a(3, 16, 3);     // always the built-in kernels
 *     nn::conv2d<float, backend::blas>   b(3, 16, 3);     // im2col + gemm (float, double)
 *     nn::conv2d<float, backend::onednn> c(3, 16, 3);     // oneDNN (float)
 *     nn::conv1d<double, backend::native> d(2, 4, 3);     // 1-d and 3-d take it the same way
 * These layers work in `batch_layout::batch_first` (batch dimension first, see nn/layout.hpp). To train them
 * with `trainer`, give it that layout, and put `nn::flatten` and `nn::linear(..., batch_first)` after them:
 *
 *     nn::sequential model{nn::conv2d<float>(1, 4, 3), nn::relu<float>{}, nn::flatten<float>{},
 *                          nn::linear<float>(4 * 6 * 6, 2, nn::batch_layout::batch_first), nn::softmax<float>(-1)};
 *     nn::trainer trainer(model, loss, opt, nn::batch_layout::batch_first);
 *
 * `nn::conv1d` is `conv_layer<1, T>`: the same constructor (with dilation and groups) and the same weight
 * layout {out, in / groups, kernel}.
 */

#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

#include <cognitive/backend/tags.hpp>
#include <cognitive/log/report.hpp>
#include <cognitive_learn/functional/convolution.hpp>
#include <cognitive_learn/functional/conv.hpp>
#include <cognitive_learn/nn/module.hpp>

namespace cognitive::learn::nn {
    template<std::size_t D, class T, backend::selector B = backend::automatic, device::kind V = device::kind::cpu>
    class conv_layer : public module<conv_layer<D, T, B, V>, T, V> {
    public:
        using extents = std::array<std::size_t, D>;

        /// The backend this layer runs its convolution on (forward and both gradients).
        using backend_type = B;

        /// The same value in every spatial dimension.
        conv_layer(std::size_t in_channels, std::size_t out_channels, std::size_t kernel, std::size_t stride = 1,
                   std::size_t padding = 0, std::size_t dilation = 1, std::size_t groups = 1)
            : conv_layer(in_channels, out_channels, fill(kernel), fill(stride), fill(padding), fill(dilation), groups) {}

        /// One value per spatial dimension.
        conv_layer(std::size_t in_channels, std::size_t out_channels, extents kernel, extents stride = fill(1),
                   extents padding = fill(0), extents dilation = fill(1), std::size_t groups = 1)
            : in_(in_channels), out_(out_channels), kernel_(kernel), groups_(groups) {
            for (std::size_t i = 0; i < D; ++i) {
                if (kernel[i] == 0) log::raise<log::code::conv_kernel>(name(), kernel[i]);
                if (stride[i] == 0) log::raise<log::code::conv_stride>(name(), stride[i]);
            }
            options_.stride = stride;
            options_.padding = padding;
            options_.dilation = dilation;
            options_.groups = groups;
            if (groups == 0 || in_channels % groups != 0 || out_channels % groups != 0) {
                log::raise<log::code::conv_groups>(name(), groups, in_channels, out_channels);
            }

            shape_t weight_shape{out_channels, in_channels / groups};
            std::size_t fan_in = in_channels / groups;
            for (std::size_t k : kernel) { weight_shape.push_back(k); fan_in *= k; }
            weight_ = this->parameter(tensor<T>::randn(weight_shape)
                                      * static_cast<T>(1.0 / std::sqrt(static_cast<double>(std::max<std::size_t>(fan_in, 1)))));
            bias_ = this->parameter(tensor<T>::zeros({out_channels}));
        }

        /// `x` is {in_channels, ...} (one sample) or {N, in_channels, ...} (a batch); the output has the same rank.
        tensor<T, V> forward(const tensor<T, V>& x) {
            if constexpr (D == 1) return functional::conv1d<B>(x, weight_, bias_, options_);
            else if constexpr (D == 2) return functional::conv2d<B>(x, weight_, bias_, options_);
            else return functional::conv3d<B>(x, weight_, bias_, options_);
        }

        /// Appends the weight, then the bias.
        void collect_parameters(std::vector<tensor<T, V>*>& out) {
            out.push_back(&weight_);
            out.push_back(&bias_);
        }

        std::size_t in_channels() const noexcept { return in_; }
        std::size_t out_channels() const noexcept { return out_; }
        const extents& kernel() const noexcept { return kernel_; }
        const extents& stride() const noexcept { return options_.stride; }
        const extents& padding() const noexcept { return options_.padding; }
        const extents& dilation() const noexcept { return options_.dilation; }
        std::size_t groups() const noexcept { return groups_; }

    private:
        static constexpr extents fill(std::size_t v) noexcept {
            extents a{};
            for (auto& x : a) x = v;
            return a;
        }
        static constexpr const char* name() noexcept { return D == 1 ? "conv1d()" : D == 2 ? "conv2d()" : "conv3d()"; }

        std::size_t in_;
        std::size_t out_;
        extents kernel_;
        std::size_t groups_;
        cognitive::conv_options<D> options_;
        tensor<T, V> weight_ = tensor<T, V>::zeros({0});
        tensor<T, V> bias_ = tensor<T, V>::zeros({0});
    };
    
    /// One-dimensional convolution layer: x {N, C, L} or {C, L}.
    template<class T, backend::selector B = backend::automatic, device::kind V = device::kind::cpu>
    using conv1d = conv_layer<1, T, B, V>;

    /// Two-dimensional convolution layer: x {N, C, H, W} or {C, H, W}.
    template<class T, backend::selector B = backend::automatic, device::kind V = device::kind::cpu>
    using conv2d = conv_layer<2, T, B, V>;

    /// Three-dimensional convolution layer: x {N, C, D, H, W} or {C, D, H, W}.
    template<class T, backend::selector B = backend::automatic, device::kind V = device::kind::cpu>
    using conv3d = conv_layer<3, T, B, V>;
}
