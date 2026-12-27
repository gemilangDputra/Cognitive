#pragma once

#include <type_traits>
#include <algorithm>
#include <cstddef>
#include <vector>
#include <cognitive/log/report.hpp>
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/geometry/validate.hpp>
#include <cognitive/tensor/core.hpp>
#include <cognitive_learn/module.hpp>

/**
 * @file layer_norm.hpp
 * @brief Implementation behind cognitive_learn/functional/layer_norm.hpp: validation, kernel calls, autograd.
 */

namespace cognitive::learn::functional {
    namespace detail {
        /// Mean over every dimension in `dims` (ascending), kept as size 1 so the result broadcasts against `x`.
        template<class T, device::kind D = device::kind::cpu>
        tensor<T, D> mean_over(const tensor<T, D>& x, const std::vector<std::size_t>& dims) {
            tensor<T, D> m = x;
            for (auto it = dims.rbegin(); it != dims.rend(); ++it) m = m.mean(static_cast<std::ptrdiff_t>(*it), true);
            return m;
        }

        /// `(x - mean) / sqrt(var + eps)` with the statistics taken over `dims` (ascending), then `* weight + bias`
        /// where those are given. `weight` and `bias` only have to broadcast against `x`.
        template<class T, device::kind D = device::kind::cpu>
        tensor<T, D> normalize_over(const tensor<T, D>& x, const std::vector<std::size_t>& dims, const std::type_identity_t<tensor<T, D>>* weight,
                                 const std::type_identity_t<tensor<T, D>>* bias, double eps) {
            if (!(eps >= 0.0)) log::raise<log::code::norm_eps>("layer_norm()", eps);
            const tensor<T, D> centered = x - mean_over(x, dims);
            const tensor<T, D> var = mean_over(centered * centered, dims);
            tensor<T, D> y = centered * (var + static_cast<T>(eps)).rsqrt();
            if (weight) y = y * *weight;
            if (bias) y = y + *bias;
            return y;
        }

        /// Dimensions `ndim - k .. ndim - 1`, after checking that `normalized_shape` matches the end of `x`.
        template<class T, device::kind D = device::kind::cpu>
        std::vector<std::size_t> trailing_dims(const tensor<T, D>& x, const shape_t& normalized_shape) {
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

        template<class T, device::kind D = device::kind::cpu>
        void require_shape(const tensor<T, D>& t, const shape_t& expected, const char* name) {
            if (t.shape() != expected) log::raise<log::code::norm_parameter>("layer_norm()", name, shape_text(expected), shape_text(t.shape()));
        }
    }
}
