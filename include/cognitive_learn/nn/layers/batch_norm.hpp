#pragma once

/**
 * @file nn/layers/batch_norm.hpp
 * @brief Batch normalization with a trainable scale and shift, and running statistics for evaluation.
 *
 *     nn::batch_norm<float> bn(16, 1e-5, 0.1, true, nn::batch_layout::batch_first);   // x {N, 16} or {N, 16, ...}
 *     nn::batch_norm<float> b2(16);                       // columns layout: x {16, N}
 *     auto y = bn(x);                                     // training: batch statistics, running ones updated
 *     bn.eval();
 *     auto z = bn(x);                                     // evaluation: the running statistics
 *
 * The channels are dimension 1 for `batch_first` (like the output of `nn::conv2d`) and dimension 0 for `columns`.
 * Every other dimension is reduced. In training mode a batch needs more than one value per channel.
 * `running_mean()` starts as zeros and `running_var()` as ones; they are buffers, not parameters, so the
 * optimizer does not see them. The weight starts as ones and the bias as zeros; with `affine = false` there
 * are no parameters. Inside `nn::sequential`, `model.eval()` / `model.train()` switch it, and the `trainer`
 * does it for `fit`, `predict` and `evaluate`. `functional::batch_norm` is the same without a layer object.
 */

#include <cognitive_learn/functional/batch_norm.hpp>
#include <cognitive_learn/nn/layout.hpp>
#include <cognitive_learn/nn/module.hpp>

#include <cstddef>
#include <vector>

namespace cognitive::learn::nn {
    template<class T>
    class batch_norm : public module<batch_norm<T>, T> {
        public:
        /// @param num_features number of channels
        /// @param eps          added to the variance for stability, 0 or more
        /// @param momentum     weight of the new batch in the running statistics, in [0, 1]
        /// @param affine       whether weight and bias exist
        /// @param layout       `columns` (channels are dimension 0) or `batch_first` (dimension 1)
        explicit batch_norm(std::size_t num_features, double eps = 1e-5, double momentum = 0.1, bool affine = true,
                            batch_layout layout = batch_layout::columns)
            : features_(num_features), eps_(eps), momentum_(momentum), affine_(affine), layout_(layout),
              running_mean_(tensor<T>::zeros({num_features})), running_var_(tensor<T>::ones({num_features})) {
            if (!(eps >= 0.0)) log::raise<log::code::norm_eps>("batch_norm()", eps);
            if (!(momentum >= 0.0 && momentum <= 1.0)) log::raise<log::code::norm_momentum>("batch_norm()", momentum);
            if (affine_) {
                weight_ = tensor<T>::ones({num_features});
                bias_ = tensor<T>::zeros({num_features});
                weight_.set_requires_grad(true);
                bias_.set_requires_grad(true);
            }
        }

        tensor<T> forward(const tensor<T>& x) {
            const std::ptrdiff_t channel_dim = layout_ == batch_layout::columns ? 0 : 1;
            if (x.ndim() >= 2 && x.shape()[static_cast<std::size_t>(channel_dim)] != features_) {
                log::raise<log::code::batch_norm_channels>("batch_norm::forward()", features_, channel_dim,
                                                           x.shape()[static_cast<std::size_t>(channel_dim)]);
            }
            if (affine_) {
                return functional::batch_norm(x, running_mean_, running_var_, weight_, bias_, this->training(), momentum_,
                                              eps_, channel_dim);
            }
            return functional::batch_norm(x, running_mean_, running_var_, this->training(), momentum_, eps_, channel_dim);
        }

        /// Appends the weight, then the bias (nothing without `affine`). The running statistics are not parameters.
        void collect_parameters(std::vector<tensor<T>*>& out) {
            if (!affine_) return;
            out.push_back(&weight_);
            out.push_back(&bias_);
        }

        std::size_t num_features() const noexcept { return features_; }
        double eps() const noexcept { return eps_; }
        double momentum() const noexcept { return momentum_; }
        bool affine() const noexcept { return affine_; }
        batch_layout layout() const noexcept { return layout_; }
        const tensor<T>& running_mean() const noexcept { return running_mean_; }
        const tensor<T>& running_var() const noexcept { return running_var_; }

        private:
        std::size_t features_;
        double eps_;
        double momentum_;
        bool affine_;
        batch_layout layout_;
        tensor<T> running_mean_;
        tensor<T> running_var_;
        tensor<T> weight_ = tensor<T>::zeros({0});
        tensor<T> bias_ = tensor<T>::zeros({0});
    };
}
