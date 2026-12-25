#pragma once

/**
 * @file nn/layers/transformer.hpp
 * @brief `nn::transformer_encoder(_layer)` and `nn::transformer_decoder(_layer)`, batch first.
 *
 *     nn::transformer_encoder_layer<float> one(64, 256, {.num_heads = 8});        // width E, feed-forward width
 *     nn::transformer_encoder<float> enc(6, 64, 256, {.num_heads = 8});           // 6 layers
 *     nn::transformer_decoder<float> dec(6, 64, 256, {{.num_heads = 8}});
 *
 *     auto memory = enc(x);                // x {N, S, 64}; usable in nn::sequential
 *     auto y = dec(target, memory);        // two inputs: not usable in nn::sequential
 *
 * With `norm_first` a stack also has a final layer norm. `options.training` is ignored: dropout follows
 * `train()` / `eval()`. See functional/transformer.hpp for the equations and masks.
 */

#include <cstddef>
#include <optional>
#include <vector>

#include <cognitive_learn/functional/transformer.hpp>
#include <cognitive_learn/nn/layers/attention.hpp>
#include <cognitive_learn/nn/layers/layer_norm.hpp>
#include <cognitive_learn/nn/layers/linear.hpp>
#include <cognitive_learn/nn/module.hpp>

namespace cognitive::learn::nn {
    namespace detail {
        template<class T, class M>
        functional::attention_weights<T> attention_weights_of(M& m) {
            std::vector<tensor<T>*> p = m.parameters();    // q, q bias, k, k bias, v, v bias, out, out bias
            return {*p[0], *p[2], *p[4], *p[6], *p[1], *p[3], *p[5], *p[7]};
        }

        template<class T>
        functional::feed_forward_weights<T> feed_forward_weights_of(linear<T>& a, linear<T>& b) {
            std::vector<tensor<T>*> p = a.parameters(), q = b.parameters();
            return {*p[0], *p[1], *q[0], *q[1]};
        }

        template<class T>
        functional::norm_weights<T> norm_weights_of(layer_norm<T>& n) {
            std::vector<tensor<T>*> p = n.parameters();
            return {*p[0], *p[1]};
        }

        inline std::size_t checked_width(std::size_t width, const char* where) {
            if (width == 0) log::raise<log::code::transformer_invalid>(where, "widths and layer counts must be at least 1");
            return width;
        }
    }

    template<class T, backend::selector B = backend::automatic>
    class transformer_encoder_layer : public module<transformer_encoder_layer<T, B>, T> {
        public:
        transformer_encoder_layer(std::size_t embed, std::size_t feed_forward, functional::transformer_options options = {})
            : options_(options),
              self_(detail::checked_width(embed, "transformer_encoder_layer()"), options.num_heads),
              linear1_(embed, detail::checked_width(feed_forward, "transformer_encoder_layer()"), batch_layout::batch_first),
              linear2_(feed_forward, embed, batch_layout::batch_first),
              norm1_(embed, options.eps, true, batch_layout::batch_first),
              norm2_(embed, options.eps, true, batch_layout::batch_first) {}

        tensor<T> forward(const tensor<T>& x) { return forward(x, nullptr); }

        tensor<T> forward(const tensor<T>& x, const tensor<T>* mask) {
            functional::transformer_options o = options_;
            o.training = this->training();
            return functional::transformer_encoder_layer<B>(x, weights(), o, mask);
        }

        /// The current parameters in the form the function takes (the tensors share storage with the layer).
        functional::transformer_encoder_weights<T> weights() {
            return {detail::attention_weights_of<T>(self_), detail::feed_forward_weights_of(linear1_, linear2_),
                    detail::norm_weights_of(norm1_), detail::norm_weights_of(norm2_)};
        }

        void collect_parameters(std::vector<tensor<T>*>& out) {
            self_.collect_parameters(out);
            linear1_.collect_parameters(out);
            linear2_.collect_parameters(out);
            norm1_.collect_parameters(out);
            norm2_.collect_parameters(out);
        }

        private:
        functional::transformer_options options_;
        multi_head_attention<T, B> self_;
        linear<T> linear1_, linear2_;
        layer_norm<T> norm1_, norm2_;
    };

    template<class T, backend::selector B = backend::automatic>
    class transformer_decoder_layer : public module<transformer_decoder_layer<T, B>, T> {
        public:
        transformer_decoder_layer(std::size_t embed, std::size_t feed_forward,
                                  functional::transformer_decoder_options options = {})
            : options_(options),
              self_(detail::checked_width(embed, "transformer_decoder_layer()"), options.num_heads),
              cross_(embed, options.num_heads),
              linear1_(embed, detail::checked_width(feed_forward, "transformer_decoder_layer()"), batch_layout::batch_first),
              linear2_(feed_forward, embed, batch_layout::batch_first),
              norm1_(embed, options.eps, true, batch_layout::batch_first),
              norm2_(embed, options.eps, true, batch_layout::batch_first),
              norm3_(embed, options.eps, true, batch_layout::batch_first) {}

        tensor<T> forward(const tensor<T>& x, const tensor<T>& memory, const tensor<T>* target_mask = nullptr,
                          const tensor<T>* memory_mask = nullptr) {
            functional::transformer_decoder_options o = options_;
            o.training = this->training();
            return functional::transformer_decoder_layer<B>(x, memory, weights(), o, target_mask, memory_mask);
        }
        tensor<T> operator()(const tensor<T>& x, const tensor<T>& memory) { return forward(x, memory); }

        functional::transformer_decoder_weights<T> weights() {
            return {detail::attention_weights_of<T>(self_), detail::attention_weights_of<T>(cross_),
                    detail::feed_forward_weights_of(linear1_, linear2_), detail::norm_weights_of(norm1_),
                    detail::norm_weights_of(norm2_), detail::norm_weights_of(norm3_)};
        }

        void collect_parameters(std::vector<tensor<T>*>& out) {
            self_.collect_parameters(out);
            cross_.collect_parameters(out);
            linear1_.collect_parameters(out);
            linear2_.collect_parameters(out);
            norm1_.collect_parameters(out);
            norm2_.collect_parameters(out);
            norm3_.collect_parameters(out);
        }

        private:
        functional::transformer_decoder_options options_;
        multi_head_attention<T, B> self_, cross_;
        linear<T> linear1_, linear2_;
        layer_norm<T> norm1_, norm2_, norm3_;
    };

    /// `num_layers` encoder layers, each with its own parameters.
    template<class T, backend::selector B = backend::automatic>
    class transformer_encoder : public module<transformer_encoder<T, B>, T> {
        public:
        transformer_encoder(std::size_t num_layers, std::size_t embed, std::size_t feed_forward,
                            functional::transformer_options options = {}) {
            detail::checked_width(num_layers, "transformer_encoder()");
            layers_.reserve(num_layers);
            for (std::size_t i = 0; i < num_layers; ++i) layers_.emplace_back(embed, feed_forward, options);
            if (options.norm_first) norm_.emplace(embed, options.eps, true, batch_layout::batch_first);
        }

        tensor<T> forward(const tensor<T>& x) { return forward(x, nullptr); }

        tensor<T> forward(const tensor<T>& x, const tensor<T>* mask) {
            tensor<T> y = x;
            for (auto& layer : layers_) y = layer.forward(y, mask);
            return norm_ ? norm_->forward(y) : y;
        }

        void train(bool mode = true) {
            module<transformer_encoder<T, B>, T>::train(mode);
            for (auto& layer : layers_) layer.train(mode);
        }

        void collect_parameters(std::vector<tensor<T>*>& out) {
            for (auto& layer : layers_) layer.collect_parameters(out);
            if (norm_) norm_->collect_parameters(out);
        }

        std::size_t num_layers() const noexcept { return layers_.size(); }

        private:
        std::vector<transformer_encoder_layer<T, B>> layers_;
        std::optional<layer_norm<T>> norm_;
    };

    /// `num_layers` decoder layers, each with its own parameters; all attend to the same memory.
    template<class T, backend::selector B = backend::automatic>
    class transformer_decoder : public module<transformer_decoder<T, B>, T> {
        public:
        transformer_decoder(std::size_t num_layers, std::size_t embed, std::size_t feed_forward,
                            functional::transformer_decoder_options options = {}) {
            detail::checked_width(num_layers, "transformer_decoder()");
            layers_.reserve(num_layers);
            for (std::size_t i = 0; i < num_layers; ++i) layers_.emplace_back(embed, feed_forward, options);
            if (options.norm_first) norm_.emplace(embed, options.eps, true, batch_layout::batch_first);
        }

        tensor<T> forward(const tensor<T>& x, const tensor<T>& memory, const tensor<T>* target_mask = nullptr,
                          const tensor<T>* memory_mask = nullptr) {
            tensor<T> y = x;
            for (auto& layer : layers_) y = layer.forward(y, memory, target_mask, memory_mask);
            return norm_ ? norm_->forward(y) : y;
        }
        tensor<T> operator()(const tensor<T>& x, const tensor<T>& memory) { return forward(x, memory); }

        void train(bool mode = true) {
            module<transformer_decoder<T, B>, T>::train(mode);
            for (auto& layer : layers_) layer.train(mode);
        }

        void collect_parameters(std::vector<tensor<T>*>& out) {
            for (auto& layer : layers_) layer.collect_parameters(out);
            if (norm_) norm_->collect_parameters(out);
        }

        std::size_t num_layers() const noexcept { return layers_.size(); }

        private:
        std::vector<transformer_decoder_layer<T, B>> layers_;
        std::optional<layer_norm<T>> norm_;
    };
}
