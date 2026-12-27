#pragma once

/**
 * @file nn/layers/attention.hpp
 * @brief Attention layers, batch first ({N, L, E} or {L, E}).
 *
 *     nn::scaled_dot_product_attention<float> a;              // no parameters
 *     nn::multi_head_attention<float> mha(64, 8);             // forward(q, k, v)
 *     nn::self_attention<float> sa(64, 8, {.attention = {.causal = true}, .rotary = true});   // forward(x)
 *     nn::cross_attention<float> ca(64, 8, {}, 128);          // forward(x, context), context width 128
 *
 * `options.attention.training` is ignored: dropout follows `train()` / `eval()`. `cross_attention` takes two
 * inputs, so it cannot be put in `nn::sequential`.
 */

#include <cognitive_learn/functional/attention.hpp>
#include <cognitive_learn/nn/layers/linear.hpp>
#include <cognitive_learn/nn/module.hpp>

#include <cstddef>
#include <vector>

namespace cognitive::learn::nn {
    /// The weights of a `multi_head_attention` layer in the form the functions take (shared storage).
    template<class T, device::kind V, class M>
    functional::attention_weights<T, V> attention_weights_of(M& m) {
        std::vector<tensor<T, V>*> p = m.parameters();    // q, q bias, k, k bias, v, v bias, out, out bias
        return {*p[0], *p[2], *p[4], *p[6], *p[1], *p[3], *p[5], *p[7]};
    }

    /// `functional::scaled_dot_product_attention` as a layer. One input means self-attention.
    template<class T, backend::selector B = backend::automatic, device::kind V = device::kind::cpu>
    class scaled_dot_product_attention : public stateless_module<scaled_dot_product_attention<T, B, V>, T, V> {
        public:
        explicit scaled_dot_product_attention(functional::attention_options options = {}) : options_(options) {}

        tensor<T, V> forward(const tensor<T, V>& x) { return forward(x, x, x); }
        tensor<T, V> forward(const tensor<T, V>& q, const tensor<T, V>& k, const tensor<T, V>& v) {
            functional::attention_options o = options_;
            o.training = this->training();
            return functional::scaled_dot_product_attention<B>(q, k, v, o);
        }

        private:
        functional::attention_options options_;
    };

    template<class T, backend::selector B = backend::automatic, device::kind V = device::kind::cpu>
    class multi_head_attention : public module<multi_head_attention<T, B, V>, T, V> {
        public:
        /// @param embed       width of the query and of the result
        /// @param num_heads   must divide `embed`
        /// @param context     width of key and value, 0 for `embed`
        multi_head_attention(std::size_t embed, std::size_t num_heads, functional::multi_head_options options = {},
                             std::size_t context = 0)
            : heads_(checked(embed, num_heads)),
              options_(options),
              q_(embed, embed, batch_layout::batch_first),
              k_(context ? context : embed, embed, batch_layout::batch_first),
              v_(context ? context : embed, embed, batch_layout::batch_first),
              out_(embed, embed, batch_layout::batch_first) {}

        /// Self-attention.
        tensor<T, V> forward(const tensor<T, V>& x) { return forward(x, x, x); }

        /// `mask` is added to the scores and broadcasts to {N, heads, L, S}.
        tensor<T, V> forward(const tensor<T, V>& query, const tensor<T, V>& key, const tensor<T, V>& value,
                          const tensor<T, V>* mask = nullptr) {
            const functional::attention_weights<T, V> w = attention_weights_of<T, V>(*this);
            functional::multi_head_options o = options_;
            o.attention.training = this->training();
            return functional::multi_head_attention<B>(query, key, value, heads_, w, o, mask);
        }

        void collect_parameters(std::vector<tensor<T, V>*>& out) {
            q_.collect_parameters(out);
            k_.collect_parameters(out);
            v_.collect_parameters(out);
            out_.collect_parameters(out);
        }

        std::size_t num_heads() const noexcept { return heads_; }

        private:
        static std::size_t checked(std::size_t embed, std::size_t heads) {
            if (heads == 0 || embed == 0 || embed % heads != 0) {
                log::raise<log::code::attention_heads>("multi_head_attention()", embed, heads);
            }
            return heads;
        }

        std::size_t heads_;
        functional::multi_head_options options_;
        linear<T, V> q_, k_, v_, out_;
    };

    /// Projected attention of a sequence to itself.
    template<class T, backend::selector B = backend::automatic, device::kind V = device::kind::cpu>
    class self_attention : public module<self_attention<T, B, V>, T, V> {
        public:
        explicit self_attention(std::size_t embed, std::size_t num_heads = 1, functional::multi_head_options options = {})
            : attention_(embed, num_heads, options) {}

        tensor<T, V> forward(const tensor<T, V>& x) {
            attention_.train(this->training());
            return attention_.forward(x);
        }
        void collect_parameters(std::vector<tensor<T, V>*>& out) { attention_.collect_parameters(out); }

        private:
        multi_head_attention<T, B, V> attention_;
    };

    /// Projected attention of `x` to a second sequence.
    template<class T, backend::selector B = backend::automatic, device::kind V = device::kind::cpu>
    class cross_attention : public module<cross_attention<T, B, V>, T, V> {
        public:
        explicit cross_attention(std::size_t embed, std::size_t num_heads = 1, functional::multi_head_options options = {},
                                 std::size_t context = 0)
            : attention_(embed, num_heads, options, context) {}

        tensor<T, V> forward(const tensor<T, V>& x, const tensor<T, V>& context) {
            attention_.train(this->training());
            return attention_.forward(x, context, context);
        }
        tensor<T, V> operator()(const tensor<T, V>& x, const tensor<T, V>& context) { return forward(x, context); }
        void collect_parameters(std::vector<tensor<T, V>*>& out) { attention_.collect_parameters(out); }

        private:
        multi_head_attention<T, B, V> attention_;
    };
}
