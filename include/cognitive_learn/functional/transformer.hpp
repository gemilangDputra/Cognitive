#pragma once

/**
 * @file functional/transformer.hpp
 * @brief Transformer encoder and decoder, batch first ({N, L, E} or {L, E}).
 *
 *     auto y = F::transformer_encoder_layer(x, w);                          // one layer
 *     auto m = F::transformer_encoder(x, layers, {.num_heads = 8});         // a stack: std::vector of weights
 *     auto y = F::transformer_decoder_layer(tgt, m, dw, {.num_heads = 8});
 *     auto y = F::transformer_decoder(tgt, m, decoder_layers, {.num_heads = 8});
 *
 * Encoder layer, post-norm (default):  x = n1(x + drop(self_attention(x)));  x = n2(x + drop(ff(x)))
 *                pre-norm (`norm_first`):  x = x + drop(self_attention(n1(x)));  x = x + drop(ff(n2(x)))
 * with `ff(x) = linear2(drop(act(linear1(x))))`. The decoder layer puts attention over `memory` (the encoder
 * output) between the two, with its own norm, and its self-attention is causal unless `causal = false`.
 *
 * Masks are ADDED to the attention scores (0 keeps, -inf removes) and broadcast to {N, heads, L, S}.
 * Backend `B` is that of the attention (functional/attention.hpp).
 */

#include <type_traits>
#include <cstddef>
#include <optional>
#include <vector>

#include <cognitive_learn/activation/gelu.hpp>
#include <cognitive_learn/activation/relu.hpp>
#include <cognitive_learn/functional/attention.hpp>
#include <cognitive_learn/functional/dropout.hpp>
#include <cognitive_learn/functional/layer_norm.hpp>

namespace cognitive::learn::functional {
    enum class feed_forward_activation { relu, gelu };

    struct transformer_options {
        std::size_t num_heads = 1;
        double dropout = 0.0;
        bool training = true;          ///< dropout only acts while training
        bool norm_first = false;
        feed_forward_activation activation = feed_forward_activation::relu;
        double eps = 1e-5;             ///< of the layer norms
        bool rotary = false;           ///< RoPE in the self-attention
        bool causal = false;           ///< encoder self-attention
    };

    /// Weights {out, in} and biases {out}, as `nn::linear` in batch-first layout.
    template<class T, device::kind D = device::kind::cpu>
    struct feed_forward_weights {
        tensor<T, D> weight1, bias1;      ///< {hidden, E}, {hidden}
        tensor<T, D> weight2, bias2;      ///< {E, hidden}, {E}
    };

    template<class T, device::kind D = device::kind::cpu>
    struct norm_weights {
        tensor<T, D> weight, bias;        ///< {E}
    };

    template<class T, device::kind D = device::kind::cpu>
    struct transformer_encoder_weights {
        attention_weights<T, D> self_attention;
        feed_forward_weights<T, D> feed_forward;
        norm_weights<T, D> norm1, norm2;
    };

    template<class T, device::kind D = device::kind::cpu>
    struct transformer_decoder_weights {
        attention_weights<T, D> self_attention, cross_attention;
        feed_forward_weights<T, D> feed_forward;
        norm_weights<T, D> norm1, norm2, norm3;
    };

    struct transformer_decoder_options : transformer_options {
        bool causal_target = true;     ///< a step only attends to itself and earlier steps
    };

    namespace detail {
        template<class T, device::kind D = device::kind::cpu>
        tensor<T, D> apply_norm(const tensor<T, D>& x, const norm_weights<T, D>& n, double eps) {
            return functional::layer_norm(x, shape_t{x.shape().back()}, n.weight, n.bias, eps);
        }

        template<class T, device::kind D = device::kind::cpu>
        tensor<T, D> feed_forward(const tensor<T, D>& x, const feed_forward_weights<T, D>& w, const transformer_options& o) {
            tensor<T, D> h = x.matmul(w.weight1.transpose(0, 1)) + w.bias1;
            h = o.activation == feed_forward_activation::gelu ? activation::gelu(h) : activation::relu(h);
            h = functional::dropout(h, o.dropout, o.training);
            return h.matmul(w.weight2.transpose(0, 1)) + w.bias2;
        }

        /// One sub-layer with its residual connection and norm, in either order.
        template<class T, class Block, device::kind D = device::kind::cpu>
        tensor<T, D> sublayer(const tensor<T, D>& x, const norm_weights<T, D>& n, const transformer_options& o, Block&& block) {
            if (o.norm_first) return x + functional::dropout(block(apply_norm(x, n, o.eps)), o.dropout, o.training);
            return apply_norm(x + functional::dropout(block(x), o.dropout, o.training), n, o.eps);
        }

        inline multi_head_options attention_of(const transformer_options& o, bool causal, bool rotary) {
            multi_head_options m;
            m.attention.causal = causal;
            m.attention.dropout = o.dropout;
            m.attention.training = o.training;
            m.rotary = rotary;
            return m;
        }

        template<class T, device::kind D = device::kind::cpu>
        void check_sequence(const tensor<T, D>& x, const char* where) {
            if (x.ndim() != 2 && x.ndim() != 3) {
                log::raise<log::code::transformer_invalid>(where, "sequences need {N, L, E} or {L, E}");
            }
        }
    }

    template<backend::selector B = backend::automatic, typename T, device::kind D = device::kind::cpu>
    tensor<T, D> transformer_encoder_layer(const tensor<T, D>& x, const transformer_encoder_weights<T, D>& w,
                                        const transformer_options& opt = {}, const std::type_identity_t<tensor<T, D>>* mask = nullptr) {
        detail::check_sequence(x, "transformer_encoder_layer()");
        tensor<T, D> y = detail::sublayer(x, w.norm1, opt, [&](const tensor<T, D>& h) {
            return multi_head_attention<B>(h, h, h, opt.num_heads, w.self_attention,
                                           detail::attention_of(opt, opt.causal, opt.rotary), mask);
        });
        return detail::sublayer(y, w.norm2, opt, [&](const tensor<T, D>& h) {
            return detail::feed_forward(h, w.feed_forward, opt);
        });
    }

    /// The layers in order; `final_norm` (usual with `norm_first`) is applied to the result when given.
    template<backend::selector B = backend::automatic, typename T, device::kind D = device::kind::cpu>
    tensor<T, D> transformer_encoder(const tensor<T, D>& x, const std::vector<transformer_encoder_weights<T, D>>& layers,
                                  const transformer_options& opt = {}, const std::type_identity_t<tensor<T, D>>* mask = nullptr,
                                  const std::type_identity_t<std::optional<norm_weights<T, D>>>& final_norm = std::nullopt) {
        detail::check_sequence(x, "transformer_encoder()");
        tensor<T, D> y = x;
        for (const auto& w : layers) y = transformer_encoder_layer<B>(y, w, opt, mask);
        if (final_norm) y = detail::apply_norm(y, *final_norm, opt.eps);
        return y;
    }

    template<backend::selector B = backend::automatic, typename T, device::kind D = device::kind::cpu>
    tensor<T, D> transformer_decoder_layer(const tensor<T, D>& x, const tensor<T, D>& memory,
                                        const transformer_decoder_weights<T, D>& w,
                                        const transformer_decoder_options& opt = {},
                                        const std::type_identity_t<tensor<T, D>>* target_mask = nullptr,
                                        const std::type_identity_t<tensor<T, D>>* memory_mask = nullptr) {
        detail::check_sequence(x, "transformer_decoder_layer()");
        if (memory.ndim() != x.ndim()) {
            log::raise<log::code::transformer_invalid>("transformer_decoder_layer()",
                                                       "target and memory need the same number of dimensions");
        }
        tensor<T, D> y = detail::sublayer(x, w.norm1, opt, [&](const tensor<T, D>& h) {
            return multi_head_attention<B>(h, h, h, opt.num_heads, w.self_attention,
                                           detail::attention_of(opt, opt.causal_target, opt.rotary), target_mask);
        });
        y = detail::sublayer(y, w.norm2, opt, [&](const tensor<T, D>& h) {
            return multi_head_attention<B>(h, memory, memory, opt.num_heads, w.cross_attention,
                                           detail::attention_of(opt, false, false), memory_mask);
        });
        return detail::sublayer(y, w.norm3, opt, [&](const tensor<T, D>& h) {
            return detail::feed_forward(h, w.feed_forward, opt);
        });
    }

    template<backend::selector B = backend::automatic, typename T, device::kind D = device::kind::cpu>
    tensor<T, D> transformer_decoder(const tensor<T, D>& x, const tensor<T, D>& memory,
                                  const std::vector<transformer_decoder_weights<T, D>>& layers,
                                  const transformer_decoder_options& opt = {}, const std::type_identity_t<tensor<T, D>>* target_mask = nullptr,
                                  const std::type_identity_t<tensor<T, D>>* memory_mask = nullptr,
                                  const std::type_identity_t<std::optional<norm_weights<T, D>>>& final_norm = std::nullopt) {
        detail::check_sequence(x, "transformer_decoder()");
        tensor<T, D> y = x;
        for (const auto& w : layers) y = transformer_decoder_layer<B>(y, memory, w, opt, target_mask, memory_mask);
        if (final_norm) y = detail::apply_norm(y, *final_norm, opt.eps);
        return y;
    }
}
