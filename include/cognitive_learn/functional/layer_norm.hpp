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
#include <cognitive/geometry/validate.hpp>
#include <cognitive/tensor/core.hpp>
#include <cognitive_learn/module.hpp>
#include <cognitive_learn/kernel/impl/layer_norm.hpp>

namespace cognitive::learn::functional {

    /// Normalizes the last `normalized_shape.size()` dimensions of `x`; no scale and no shift.
    template<typename T, device::kind D = device::kind::cpu> requires properties::can_float_math<T>
    tensor<T, D> layer_norm(const tensor<T, D>& x, const shape_t& normalized_shape, double eps = 1e-5) {
        return detail::normalize_over<T>(x, detail::trailing_dims(x, normalized_shape), nullptr, nullptr, eps);
    }

    /// The same, then `* weight + bias` (both of shape `normalized_shape`).
    template<typename T, device::kind D = device::kind::cpu> requires properties::can_float_math<T>
    tensor<T, D> layer_norm(const tensor<T, D>& x, const shape_t& normalized_shape, const tensor<T, D>& weight,
                         const tensor<T, D>& bias, double eps = 1e-5) {
        const auto dims = detail::trailing_dims(x, normalized_shape);
        detail::require_shape(weight, normalized_shape, "weight");
        detail::require_shape(bias, normalized_shape, "bias");
        return detail::normalize_over<T>(x, dims, &weight, &bias, eps);
    }
}
