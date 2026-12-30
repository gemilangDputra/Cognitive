#pragma once

#include <type_traits>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <type_traits>
#include <vector>
#include <cognitive/log/report.hpp>
#include <cognitive/ops/arithmetic.hpp>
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
        template<backend::selector B, typename T, device::kind D = device::kind::cpu>
        tensor<T, D> attend(const tensor<T, D>& q, const tensor<T, D>& k, const tensor<T, D>& v, const std::type_identity_t<tensor<T, D>>* mask,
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
            // `native` is strict: the scaling and the masks stay on the native kernels too (the other named
            // backends cover the products and the softmax only, see functional/attention.hpp).
            constexpr bool strict_native = D == device::kind::cpu && std::same_as<B, backend::native>;
            const auto add_to_scores = [](const tensor<T, D>& s, const tensor<T, D>& addend) {
                if constexpr (strict_native) return cognitive::add<backend::native>(s, addend);
                else return s + addend;
            };
            tensor<T, D> scores = [&] {
                if constexpr (strict_native) {
                    return cognitive::multiply<backend::native>(q.template matmul<B>(k.transpose(-2, -1)),
                                                                tensor<T, D>::full({}, scale));
                } else if constexpr (D == device::kind::cpu) return q.template matmul<B>(k.transpose(-2, -1)) * scale;
                else return q.matmul(k.transpose(-2, -1)) * scale;
            }();
            if (mask) scores = add_to_scores(scores, *mask);
            if (opt.causal) {
                const std::size_t l = q.shape()[n - 2], s = k.shape()[n - 2];
                if constexpr (D == device::kind::cpu) {
                    const T low = std::numeric_limits<T>::has_infinity ? static_cast<T>(-std::numeric_limits<T>::infinity())
                                                                       : std::numeric_limits<T>::lowest();
                    std::vector<T> causal(l * s, T{0});
                    for (std::size_t t = 0; t < l; ++t) {
                        for (std::size_t j = t + 1; j < s; ++j) causal[t * s + j] = low;
                    }
                    scores = add_to_scores(scores, tensor<T, D>::from_flat(shape_t{l, s}, causal));
                } else {
                    // log(1) = 0 keeps a score, log(0) = -inf hides it; built on the device.
                    using Ids = tensor<std::int64_t, D>;
                    const Ids later = Ids::arange(static_cast<std::int64_t>(s));
                    const Ids step = Ids::arange(static_cast<std::int64_t>(l)).reshape({static_cast<std::ptrdiff_t>(l), 1});
                    scores = scores + (later <= step).template astype<T>().log();
                }
            }
            using softmax_backend = std::conditional_t<
                std::is_same_v<B, backend::native> || std::is_same_v<B, backend::onednn>, B, backend::automatic>;
            tensor<T, D> weights = activation::softmax<softmax_backend>(scores, -1);
            if (opt.dropout != 0.0) weights = dropout(weights, opt.dropout, opt.training);
            if constexpr (D == device::kind::cpu) return weights.template matmul<B>(v);
            else return weights.matmul(v);
        }
    }
}

namespace cognitive::learn::functional {
    namespace detail {
        template<typename T, device::kind D = device::kind::cpu>
        tensor<T, D> project(const tensor<T, D>& x, const tensor<T, D>& w, const std::optional<tensor<T, D>>& bias) {
            tensor<T, D> y = x.matmul(w.transpose(0, 1));
            if (bias) y = y + *bias;
            return y;
        }

        /// {N, L, H * D} -> {N, H, L, D}
        template<typename T, device::kind D = device::kind::cpu>
        tensor<T, D> split_heads(const tensor<T, D>& x, std::size_t heads) {
            const auto i = [](std::size_t s) { return static_cast<std::ptrdiff_t>(s); };
            const std::vector<std::ptrdiff_t> order{0, 2, 1, 3};
            return x.reshape({i(x.shape()[0]), i(x.shape()[1]), i(heads), i(x.shape()[2] / heads)})
                    .permute(std::span<const std::ptrdiff_t>(order));
        }
    }
}
