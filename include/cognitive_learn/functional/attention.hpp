#pragma once

/**
 * @file functional/attention.hpp
 * @brief Scaled dot-product, self, cross and multi-head attention. Batch first.
 *
 *     auto y = F::scaled_dot_product_attention(q, k, v, {.causal = true});
 *     auto y = F::scaled_dot_product_attention<backend::onednn>(q, k, v, mask);
 *     auto y = F::self_attention(x);                      // sdpa(x, x, x)
 *     auto y = F::cross_attention(x, context);            // sdpa(x, context, context)
 *     auto y = F::multi_head_attention(q, k, v, 8, weights);
 *
 * Shapes: q {..., L, D}, k {..., S, D}, v {..., S, Dv}, result {..., L, Dv}; the leading dimensions are
 * equal. `mask` is ADDED to the scores and broadcasts to {..., L, S} (0 keeps, -inf removes). A row with
 * every position removed gives NaN. `causal` removes position s > t.
 *
 * Backend `B` runs the two matrix products and the softmax: `automatic`, `native`, `onednn` (strict, float),
 * or `blas` / `eigen` for the products only. Gradients come from autograd of those operations.
 */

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
#include <cognitive_learn/kernel/impl/attention.hpp>

namespace cognitive::learn::functional {

    template<backend::selector B = backend::automatic, typename T>
    tensor<T> scaled_dot_product_attention(const tensor<T>& q, const tensor<T>& k, const tensor<T>& v,
                                           const attention_options& opt = {}) {
        return detail::attend<B, T>(q, k, v, nullptr, opt);
    }

    template<backend::selector B = backend::automatic, typename T>
    tensor<T> scaled_dot_product_attention(const tensor<T>& q, const tensor<T>& k, const tensor<T>& v,
                                           const tensor<T>& mask, const attention_options& opt = {}) {
        return detail::attend<B, T>(q, k, v, &mask, opt);
    }

    /// Attention of a sequence to itself, without projections.
    template<backend::selector B = backend::automatic, typename T>
    tensor<T> self_attention(const tensor<T>& x, const attention_options& opt = {}) {
        return detail::attend<B, T>(x, x, x, nullptr, opt);
    }

    /// Attention of `x` to `context`, without projections.
    template<backend::selector B = backend::automatic, typename T>
    tensor<T> cross_attention(const tensor<T>& x, const tensor<T>& context, const attention_options& opt = {}) {
        return detail::attend<B, T>(x, context, context, nullptr, opt);
    }

    /// Projections of multi-head attention: weights {out, in} as in `nn::linear`, optional biases {out}.
    template<typename T>
    struct attention_weights {
        tensor<T> q, k, v, out;
        std::optional<tensor<T>> q_bias{}, k_bias{}, v_bias{}, out_bias{};
    };


    /**
     * @brief Multi-head attention: query {N, L, E} or {L, E}; key and value with S steps.
     * The width of `w.q` (its rows) must divide by `num_heads`. `mask` broadcasts to {N, heads, L, S}.
     */
    template<backend::selector B = backend::automatic, typename T>
    tensor<T> multi_head_attention(const tensor<T>& query, const tensor<T>& key, const tensor<T>& value,
                                   std::size_t num_heads, const attention_weights<T>& w,
                                   const multi_head_options& opt = {}, const tensor<T>* mask = nullptr) {
        constexpr const char* where = "multi_head_attention()";
        const bool batched = query.ndim() == 3;
        if ((query.ndim() != 2 && !batched) || key.ndim() != query.ndim() || value.ndim() != query.ndim()) {
            log::raise<log::code::attention_shape>(where, "query, key and value must all be {N, L, E} or all {L, E}");
        }
        const std::size_t width = w.q.shape()[0];
        if (num_heads == 0 || width % num_heads != 0 || w.v.shape()[0] % num_heads != 0) {
            log::raise<log::code::attention_heads>(where, width, num_heads);
        }
        const auto batch = [&](const tensor<T>& t) { return batched ? t : t.unsqueeze(0); };
        tensor<T> q = detail::split_heads(detail::project(batch(query), w.q, w.q_bias), num_heads);
        tensor<T> k = detail::split_heads(detail::project(batch(key), w.k, w.k_bias), num_heads);
        const tensor<T> v = detail::split_heads(detail::project(batch(value), w.v, w.v_bias), num_heads);
        if (opt.rotary) {
            q = rotary_embedding(q, opt.rotary_offset);
            k = rotary_embedding(k, opt.rotary_offset);
        }
        const tensor<T> heads = detail::attend<B, T>(q, k, v, mask, opt.attention);
        const std::vector<std::ptrdiff_t> order{0, 2, 1, 3};
        const tensor<T> merged = heads.permute(std::span<const std::ptrdiff_t>(order))
                                     .copy()      // reshape needs contiguous data
                                     .reshape({static_cast<std::ptrdiff_t>(heads.shape()[0]),
                                               static_cast<std::ptrdiff_t>(heads.shape()[2]),
                                               static_cast<std::ptrdiff_t>(heads.shape()[1] * heads.shape()[3])});
        const tensor<T> out = detail::project(merged, w.out, w.out_bias);
        return batched ? out : out.squeeze(0);
    }
}
