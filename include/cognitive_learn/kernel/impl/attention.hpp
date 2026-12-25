#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <type_traits>
#include <vector>
#include <cognitive/log/report.hpp>
#include <cognitive/ops/matmul.hpp>
#include <cognitive/tensor/tensor.hpp>
#include <cognitive_learn/activation/softmax.hpp>
#include <cognitive_learn/functional/dropout.hpp>
#include <cognitive_learn/functional/positional.hpp>
#include <cognitive_learn/functional/attention_plan.hpp>

/**
 * @file attention.hpp
 * @brief Implementation behind cognitive_learn/functional/attention.hpp: validation, kernel calls, autograd.
 */

namespace cognitive::learn::functional {
    namespace detail {
        template<backend::selector B, typename T>
        tensor<T> attend(const tensor<T>& q, const tensor<T>& k, const tensor<T>& v, const tensor<T>* mask,
                         const attention_options& opt) {
            constexpr const char* where = "scaled_dot_product_attention()";
            const std::size_t n = q.ndim();
            bool ok = n >= 2 && k.ndim() == n && v.ndim() == n;
            if (ok) {
                for (std::size_t i = 0; i + 2 < n; ++i) ok = ok && q.shape()[i] == k.shape()[i] && q.shape()[i] == v.shape()[i];
                ok = ok && q.shape()[n - 1] == k.shape()[n - 1] && k.shape()[n - 2] == v.shape()[n - 2] && q.shape()[n - 1] > 0;
            }
            if (!ok) log::raise<log::code::attention_shape>(where, "q, k and v need {..., L, D}, {..., S, D}, {..., S, Dv}");

            const T scale = static_cast<T>(1.0 / std::sqrt(static_cast<double>(q.shape()[n - 1])));
            tensor<T> scores = q.template matmul<B>(k.transpose(-2, -1)) * scale;
            if (mask) scores = scores + *mask;
            if (opt.causal) {
                const std::size_t l = q.shape()[n - 2], s = k.shape()[n - 2];
                const T low = std::numeric_limits<T>::has_infinity ? static_cast<T>(-std::numeric_limits<T>::infinity())
                                                                   : std::numeric_limits<T>::lowest();
                std::vector<T> causal(l * s, T{0});
                for (std::size_t t = 0; t < l; ++t) {
                    for (std::size_t j = t + 1; j < s; ++j) causal[t * s + j] = low;
                }
                scores = scores + tensor<T>::from_flat(shape_t{l, s}, causal);
            }
            using softmax_backend = std::conditional_t<
                std::is_same_v<B, backend::native> || std::is_same_v<B, backend::onednn>, B, backend::automatic>;
            tensor<T> weights = activation::softmax<softmax_backend>(scores, -1);
            if (opt.dropout != 0.0) weights = dropout(weights, opt.dropout, opt.training);
            return weights.template matmul<B>(v);
        }
    }
}

namespace cognitive::learn::functional {
    namespace detail {
        template<typename T>
        tensor<T> project(const tensor<T>& x, const tensor<T>& w, const std::optional<tensor<T>>& bias) {
            tensor<T> y = x.matmul(w.transpose(0, 1));
            if (bias) y = y + *bias;
            return y;
        }

        /// {N, L, H * D} -> {N, H, L, D}
        template<typename T>
        tensor<T> split_heads(const tensor<T>& x, std::size_t heads) {
            const auto i = [](std::size_t s) { return static_cast<std::ptrdiff_t>(s); };
            const std::vector<std::ptrdiff_t> order{0, 2, 1, 3};
            return x.reshape({i(x.shape()[0]), i(x.shape()[1]), i(heads), i(x.shape()[2] / heads)})
                    .permute(std::span<const std::ptrdiff_t>(order));
        }
    }
}
