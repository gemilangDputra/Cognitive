#pragma once

/**
 * @file nn/layers/layer_norm.hpp
 * @brief Layer normalization with a trainable scale and shift.
 *
 *     nn::layer_norm<float> ln(16, 1e-5, true, nn::batch_layout::batch_first);   // x {..., 16}
 *     nn::layer_norm<float> l2({4, 16}, 1e-5, true, nn::batch_layout::batch_first);   // the last two dimensions
 *     nn::layer_norm<float> l3(16);                       // columns layout: x {16, N}
 *
 * Each sample is turned into `(x - mean) / sqrt(var + eps)` (biased variance) and then `* weight + bias`.
 *   batch_first   the last `normalized_shape.size()` dimensions; weight and bias have shape `normalized_shape`.
 *   columns       the features, dimension 0, of x {features, N}; the shape has one number and weight and bias
 *                 are {features, 1}, like the bias of `nn::linear`.
 * The weight starts as ones and the bias as zeros. With `affine = false` there are no parameters.
 * The same layout value must be given to the layers around it (see nn/layout.hpp).
 * `functional::layer_norm` is the same without a layer object.
 */

#include <cognitive_learn/functional/layer_norm.hpp>
#include <cognitive_learn/nn/layout.hpp>
#include <cognitive_learn/nn/module.hpp>

#include <cstddef>
#include <vector>

namespace cognitive::learn::nn {
    template<class T, device::kind V = device::kind::cpu>
    class layer_norm : public module<layer_norm<T, V>, T, V> {
        public:
        /// @param normalized_shape the dimensions to normalize (one number for `columns`)
        /// @param eps              added to the variance for stability, 0 or more
        /// @param affine           whether weight and bias exist
        /// @param layout           `columns` (x {features, N}) or `batch_first` (x {N, ..., normalized_shape})
        layer_norm(shape_t normalized_shape, double eps = 1e-5, bool affine = true, batch_layout layout = batch_layout::columns)
            : shape_(std::move(normalized_shape)), eps_(eps), affine_(affine), layout_(layout) {
            if (!(eps >= 0.0)) log::raise<log::code::norm_eps>("layer_norm()", eps);
            if (shape_.empty()) log::raise<log::code::norm_shape>("layer_norm()", "(none)", shape_text(shape_));
            if (layout_ == batch_layout::columns && shape_.size() != 1) {
                log::raise<log::code::layer_norm_layout>("layer_norm()", shape_text(shape_));
            }
            if (affine_) {
                const shape_t parameter_shape = layout_ == batch_layout::columns ? shape_t{shape_[0], 1} : shape_;
                weight_ = this->parameter(tensor<T>::ones(parameter_shape));
                bias_ = this->parameter(tensor<T>::zeros(parameter_shape));
            }
        }

        /// One dimension of `features` values.
        explicit layer_norm(std::size_t features, double eps = 1e-5, bool affine = true,
                            batch_layout layout = batch_layout::columns)
            : layer_norm(shape_t{features}, eps, affine, layout) {}

        tensor<T, V> forward(const tensor<T, V>& x) {
            if (layout_ == batch_layout::batch_first) {
                if (affine_) return functional::layer_norm(x, shape_, weight_, bias_, eps_);
                return functional::layer_norm(x, shape_, eps_);
            }
            if (x.ndim() == 0 || x.shape()[0] != shape_[0]) {
                log::raise<log::code::norm_shape>("layer_norm::forward()", shape_text(x.shape()), shape_text(shape_));
            }
            return functional::detail::normalize_over<T>(x, {0}, affine_ ? &weight_ : nullptr, affine_ ? &bias_ : nullptr, eps_);
        }

        /// Appends the weight, then the bias (nothing without `affine`).
        void collect_parameters(std::vector<tensor<T, V>*>& out) {
            if (!affine_) return;
            out.push_back(&weight_);
            out.push_back(&bias_);
        }

        const shape_t& normalized_shape() const noexcept { return shape_; }
        double eps() const noexcept { return eps_; }
        bool affine() const noexcept { return affine_; }
        batch_layout layout() const noexcept { return layout_; }

        private:
        shape_t shape_;
        double eps_;
        bool affine_;
        batch_layout layout_;
        tensor<T, V> weight_ = tensor<T, V>::zeros({0});
        tensor<T, V> bias_ = tensor<T, V>::zeros({0});
    };
}
