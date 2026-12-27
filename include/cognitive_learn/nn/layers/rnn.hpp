#pragma once

/**
 * @file nn/layers/rnn.hpp
 * @brief `nn::rnn`, `nn::lstm`, `nn::gru`: the layer form of `functional::rnn` / `lstm` / `gru`.
 *
 *     nn::lstm<float> l(16, 32);                                   // input, hidden
 *     nn::gru<float> g(16, 32, {.num_layers = 2, .bidirectional = true, .dropout = 0.1});
 *     nn::rnn<float, backend::onednn> r(16, 32, {.nonlinearity = functional::nonlinearity::relu});
 *
 *     auto y = l(x);                  // x {N, L, 16} -> {N, L, 32}; usable in nn::sequential
 *     auto s = l.run(x);              // s.output, s.hidden, s.cell
 *     auto t = l.run(x, s.hidden, s.cell);
 *
 * Weights start uniform in [-1/sqrt(hidden), 1/sqrt(hidden)). Parameters are listed per layer and direction:
 * weight_ih, weight_hh, then (with `bias`) bias_ih, bias_hh. Dropout follows `train()` / `eval()`.
 */

#include <cmath>
#include <cstddef>
#include <vector>

#include <cognitive_learn/functional/rnn.hpp>
#include <cognitive_learn/nn/module.hpp>

namespace cognitive::learn::nn {
    struct recurrent_options {
        std::size_t num_layers = 1;
        bool bidirectional = false;
        bool batch_first = true;
        bool bias = true;
        double dropout = 0.0;      ///< on the output of every layer but the last
        functional::nonlinearity nonlinearity = functional::nonlinearity::tanh;   ///< `rnn` only
    };

    namespace detail {
        /// The weights and settings the three recurrent layers share.
        template<class Derived, class T, device::kind V>
        class recurrent_base : public module<Derived, T, V> {
            public:
            std::size_t input_size() const noexcept { return input_; }
            std::size_t hidden_size() const noexcept { return hidden_; }
            const recurrent_options& options() const noexcept { return options_; }

            /// Weights of layer `l`, direction `d` (1 is the reversed one).
            functional::rnn_weights<T, V>& weights(std::size_t l, std::size_t d = 0) {
                return weights_.at(l * (options_.bidirectional ? 2 : 1) + d);
            }

            void collect_parameters(std::vector<tensor<T, V>*>& out) {
                for (functional::rnn_weights<T, V>& w : weights_) {
                    out.push_back(&w.weight_ih);
                    out.push_back(&w.weight_hh);
                    if (w.bias_ih) out.push_back(&*w.bias_ih);
                    if (w.bias_hh) out.push_back(&*w.bias_hh);
                }
            }

            protected:
            recurrent_base(std::size_t input, std::size_t hidden, std::size_t gates, recurrent_options options,
                           const char* where)
                : input_(input), hidden_(hidden), options_(options) {
                if (input == 0 || hidden == 0 || options.num_layers == 0) {
                    log::raise<log::code::rnn_invalid>(where, "input size, hidden size and layers must be at least 1");
                }
                if (!(options.dropout >= 0.0 && options.dropout <= 1.0)) {
                    log::raise<log::code::dropout_probability>(where, options.dropout);
                }
                const std::size_t dirs = options.bidirectional ? 2 : 1;
                const T k = static_cast<T>(1.0 / std::sqrt(static_cast<double>(hidden)));
                const auto make = [k](shape_t shape) {
                    return recurrent_base::parameter(tensor<T>::rand(std::move(shape), -k, k));
                };
                for (std::size_t l = 0; l < options.num_layers; ++l) {
                    for (std::size_t d = 0; d < dirs; ++d) {
                        const std::size_t in = l == 0 ? input : dirs * hidden;
                        functional::rnn_weights<T, V> w{make({gates * hidden, in}), make({gates * hidden, hidden})};
                        if (options.bias) {
                            w.bias_ih = make({gates * hidden});
                            w.bias_hh = make({gates * hidden});
                        }
                        weights_.push_back(std::move(w));
                    }
                }
            }

            functional::rnn_options call_options(bool training) const {
                return {options_.bidirectional, options_.batch_first, options_.dropout, training, options_.nonlinearity};
            }

            /// The input width is checked here so that the report names the layer's size.
            void check_input(const tensor<T, V>& x, const char* where) const {
                if (x.ndim() == 0 || x.shape().back() != input_) {
                    log::raise<log::code::rnn_invalid>(where, "the input width must be " + std::to_string(input_));
                }
            }

            std::size_t input_, hidden_;
            recurrent_options options_;
            std::vector<functional::rnn_weights<T, V>> weights_;
        };
    }

#define COGNITIVE_LEARN_RECURRENT(NAME, GATES)                                                               \
    template<class T, backend::selector B = backend::automatic, device::kind V = device::kind::cpu>         \
    class NAME : public detail::recurrent_base<NAME<T, B, V>, T, V> {                                     \
        using base = detail::recurrent_base<NAME<T, B, V>, T, V>;                                                              \
        public:                                                                                              \
        NAME(std::size_t input_size, std::size_t hidden_size, recurrent_options options = {})                \
            : base(input_size, hidden_size, GATES, options, #NAME "()") {}                                   \
                                                                                                             \
        /** The output sequence only, from a zero state. */                                                  \
        tensor<T, V> forward(const tensor<T, V>& x) { return run(x).output; }                                      \
                                                                                                             \
        auto run(const tensor<T, V>& x) {                                                                       \
            this->check_input(x, #NAME "::forward()");                                                       \
            return functional::NAME<B>(x, this->weights_, this->call_options(this->training()));             \
        }                                                                                                    \
        COGNITIVE_LEARN_RECURRENT_STATE_##NAME(NAME)                                                         \
    };

#define COGNITIVE_LEARN_RECURRENT_HIDDEN(NAME)                                                               \
    auto run(const tensor<T, V>& x, const tensor<T, V>& h0) {                                                      \
        this->check_input(x, #NAME "::forward()");                                                           \
        return functional::NAME<B>(x, h0, this->weights_, this->call_options(this->training()));             \
    }
#define COGNITIVE_LEARN_RECURRENT_STATE_rnn(NAME) COGNITIVE_LEARN_RECURRENT_HIDDEN(NAME)
#define COGNITIVE_LEARN_RECURRENT_STATE_gru(NAME) COGNITIVE_LEARN_RECURRENT_HIDDEN(NAME)
#define COGNITIVE_LEARN_RECURRENT_STATE_lstm(NAME)                                                           \
    auto run(const tensor<T, V>& x, const tensor<T, V>& h0, const tensor<T, V>& c0) {                                 \
        this->check_input(x, #NAME "::forward()");                                                           \
        return functional::NAME<B>(x, h0, c0, this->weights_, this->call_options(this->training()));         \
    }

    COGNITIVE_LEARN_RECURRENT(rnn, 1)
    COGNITIVE_LEARN_RECURRENT(lstm, 4)
    COGNITIVE_LEARN_RECURRENT(gru, 3)

#undef COGNITIVE_LEARN_RECURRENT_STATE_lstm
#undef COGNITIVE_LEARN_RECURRENT_STATE_gru
#undef COGNITIVE_LEARN_RECURRENT_STATE_rnn
#undef COGNITIVE_LEARN_RECURRENT_HIDDEN
#undef COGNITIVE_LEARN_RECURRENT
}
