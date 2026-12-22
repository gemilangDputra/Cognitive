#pragma once

/**
 * @file functional/layer_norm.hpp
 * @brief Layer normalization over the last dimensions of each sample.
 *
 *     auto y = functional::layer_norm(x, {16});                    // x {..., 16}: no scale, no shift
 *     auto z = functional::layer_norm(x, {16}, gamma, beta);       // gamma, beta {16}
 *     auto w = functional::layer_norm(x, {4, 16}, gamma, beta, 1e-6);   // the last two dimensions
 *
 * Every group of values that share all leading indices is turned into
 * `(x - mean) / sqrt(var + eps)`, with the biased variance (divided by the count), then multiplied by
 * `gamma` and shifted by `beta`. `normalized_shape` must equal the last dimensions of `x`;
 * `gamma` and `beta` must have exactly that shape.
 *
 * Element type: a fractional number. Gradient: through x, gamma and beta (built from tensor operations).
 */

#include <algorithm>
#include <cstddef>
#include <vector>

#include <cognitive/log/report.hpp>
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/shape/validate.hpp>
#include <cognitive/tensor/core.hpp>
#include <cognitive_learn/module.hpp>

namespace cognitive::learn::functional {
    namespace detail {
        /// Mean over every dimension in `dims` (ascending), kept as size 1 so the result broadcasts against `x`.
        template<class T>
        tensor<T> mean_over(const tensor<T>& x, const std::vector<std::size_t>& dims) {
            tensor<T> m = x;
            for (auto it = dims.rbegin(); it != dims.rend(); ++it) m = m.mean(static_cast<std::ptrdiff_t>(*it), true);
            return m;
        }

        /// `(x - mean) / sqrt(var + eps)` with the statistics taken over `dims` (ascending), then `* weight + bias`
        /// where those are given. `weight` and `bias` only have to broadcast against `x`.
        template<class T>
        tensor<T> normalize_over(const tensor<T>& x, const std::vector<std::size_t>& dims, const tensor<T>* weight,
                                 const tensor<T>* bias, double eps) {
            if (!(eps >= 0.0)) log::raise<log::code::norm_eps>("layer_norm()", eps);
            const tensor<T> centered = x - mean_over(x, dims);
            const tensor<T> var = mean_over(centered * centered, dims);
            tensor<T> y = centered * (var + static_cast<T>(eps)).rsqrt();
            if (weight) y = y * *weight;
            if (bias) y = y + *bias;
            return y;
        }

        /// Dimensions `ndim - k .. ndim - 1`, after checking that `normalized_shape` matches the end of `x`.
        template<class T>
        std::vector<std::size_t> trailing_dims(const tensor<T>& x, const shape_t& normalized_shape) {
            const std::size_t k = normalized_shape.size();
            bool ok = k != 0 && k <= x.ndim();
            if (ok) {
                for (std::size_t i = 0; i < k; ++i) {
                    if (x.shape()[x.ndim() - k + i] != normalized_shape[i]) ok = false;
                }
            }
            if (!ok) log::raise<log::code::norm_shape>("layer_norm()", shape_text(x.shape()), shape_text(normalized_shape));
            std::vector<std::size_t> dims(k);
            for (std::size_t i = 0; i < k; ++i) dims[i] = x.ndim() - k + i;
            return dims;
        }

        template<class T>
        void require_shape(const tensor<T>& t, const shape_t& expected, const char* name) {
            if (t.shape() != expected) log::raise<log::code::norm_parameter>("layer_norm()", name, shape_text(expected), shape_text(t.shape()));
        }
    }

    /// Normalizes the last `normalized_shape.size()` dimensions of `x`; no scale and no shift.
    template<typename T> requires properties::can_float_math<T>
    tensor<T> layer_norm(const tensor<T>& x, const shape_t& normalized_shape, double eps = 1e-5) {
        return detail::normalize_over<T>(x, detail::trailing_dims(x, normalized_shape), nullptr, nullptr, eps);
    }

    /// The same, then `* weight + bias` (both of shape `normalized_shape`).
    template<typename T> requires properties::can_float_math<T>
    tensor<T> layer_norm(const tensor<T>& x, const shape_t& normalized_shape, const tensor<T>& weight,
                         const tensor<T>& bias, double eps = 1e-5) {
        const auto dims = detail::trailing_dims(x, normalized_shape);
        detail::require_shape(weight, normalized_shape, "weight");
        detail::require_shape(bias, normalized_shape, "bias");
        return detail::normalize_over<T>(x, dims, &weight, &bias, eps);
    }
}
