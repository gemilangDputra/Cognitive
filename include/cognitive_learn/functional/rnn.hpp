#pragma once

/**
 * @file functional/rnn.hpp
 * @brief `functional::rnn`, `lstm` and `gru`: stacked, optionally bidirectional recurrent layers.
 *
 *     std::vector<F::rnn_weights<float>> w{{w_ih, w_hh, b_ih, b_hh}};   // one per layer and direction
 *     auto r = F::lstm(x, w);                        // x {N, L, input}; r.output {N, L, hidden}
 *     auto r = F::lstm(x, h0, c0, w);                // h0, c0 {layers * directions, N, hidden}
 *     auto r = F::gru<backend::onednn>(x, w, {.bidirectional = true});
 *     auto r = F::rnn(x, w, {.nonlinearity = F::nonlinearity::relu});
 *
 * Weights: `weight_ih {gates * hidden, input}`, `weight_hh {gates * hidden, hidden}`, biases {gates * hidden}
 * (optional), with 1 gate for rnn, 4 for lstm (i, f, g, o) and 3 for gru (r, z, n): the layout and equations of
 * functional/rnn_layer.hpp (the same as PyTorch). Their order is layer 0, layer 0 reversed (bidirectional), layer 1, ...;
 * the number of layers follows from the number of entries. From layer 1 the input size is
 * `directions * hidden`.
 *
 * Shapes: x {N, L, input} (`batch_first`, the default), {L, N, input} otherwise, or {L, input} without a batch.
 * output has the layout of x with width `directions * hidden`; hidden and cell are
 * {layers * directions, N, hidden}, or {layers * directions, hidden} without a batch. An omitted state is zero.
 *
 * Backend `B`: see kernel/dispatch/rnn_dispatch.hpp.
 */

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include <cognitive/ops/functional.hpp>      // cat
#include <cognitive_learn/functional/rnn_layer.hpp>
#include <cognitive_learn/functional/dropout.hpp>
#include <cognitive_learn/module.hpp>

namespace cognitive::learn::functional {
    /// Activation of the Elman `rnn`.
    enum class nonlinearity { tanh, relu };

    template<class T>
    struct rnn_weights {
        tensor<T> weight_ih, weight_hh;
        std::optional<tensor<T>> bias_ih{}, bias_hh{};
    };

    struct rnn_options {
        bool bidirectional = false;
        bool batch_first = true;
        double dropout = 0.0;      ///< on the output of every layer but the last
        bool training = true;      ///< dropout only acts while training
        functional::nonlinearity nonlinearity = functional::nonlinearity::tanh;   ///< `rnn` only
    };

    template<class T>
    struct rnn_result {
        tensor<T> output, hidden;
    };

    template<class T>
    struct lstm_result {
        tensor<T> output, hidden, cell;
    };

    namespace detail {
        template<backend::selector B, class T>
        lstm_result<T> recurrent(rnn_cell cell, const tensor<T>& x, const tensor<T>* h0, const tensor<T>* c0,
                                 const std::vector<rnn_weights<T>>& weights, const rnn_options& opt,
                                 const char* where) {
            const auto fail = [&](const std::string& why) { log::raise<log::code::rnn_invalid>(where, why); };
            if (x.ndim() != 2 && x.ndim() != 3) fail("the input needs {N, L, input} or {L, input}");
            const bool batched = x.ndim() == 3;
            const std::size_t dirs = opt.bidirectional ? 2 : 1;
            if (weights.empty() || weights.size() % dirs != 0) {
                fail("one set of weights per layer and direction is needed, got " + std::to_string(weights.size()));
            }
            const std::size_t layers = weights.size() / dirs;
            if (!(opt.dropout >= 0.0 && opt.dropout <= 1.0)) {
                log::raise<log::code::dropout_probability>(where, opt.dropout);
            }

            // Work time first: {L, N, input}.
            tensor<T> seq = batched ? x : x.unsqueeze(opt.batch_first ? 0 : 1);
            if (opt.batch_first) seq = seq.transpose(0, 1);
            const std::size_t batch = seq.shape()[1];
            if (weights[0].weight_hh.ndim() != 2) fail("weight_hh needs {gates * hidden, hidden}");
            const std::size_t hidden = weights[0].weight_hh.shape()[1];

            const auto state = [&](const tensor<T>* given, const char* name) -> std::optional<tensor<T>> {
                if (!given) return std::nullopt;
                const shape_t expected = batched ? shape_t{weights.size(), batch, hidden}
                                                 : shape_t{weights.size(), hidden};
                if (given->shape() != expected) {
                    fail(std::string(name) + " must have shape " + shape_text(expected) + " but has " +
                         shape_text(given->shape()));
                }
                return batched ? *given : given->unsqueeze(1);
            };
            const std::optional<tensor<T>> hs = state(h0, "h0"), cs = state(c0, "c0");
            const tensor<T> zero = tensor<T>::zeros({batch, hidden});

            std::vector<tensor<T>> last_h, last_c;
            for (std::size_t l = 0; l < layers; ++l) {
                std::vector<tensor<T>> outputs;
                for (std::size_t d = 0; d < dirs; ++d) {
                    const std::size_t k = l * dirs + d;
                    const rnn_weights<T>& w = weights[k];
                    if (w.weight_hh.ndim() != 2 || w.weight_hh.shape()[1] != hidden) {
                        fail("every layer needs the same hidden size");
                    }
                    const auto select = [&](const std::optional<tensor<T>>& s) {
                        return s ? s->select(0, static_cast<std::ptrdiff_t>(k)) : zero;
                    };
                    const tensor<T> h = select(hs);
                    const tensor<T> c = select(cs);
                    auto r = cognitive::rnn_layer<B>(cell, seq, h, cell == rnn_cell::lstm ? &c : nullptr, w.weight_ih,
                        w.weight_hh, w.bias_ih ? &*w.bias_ih : nullptr, w.bias_hh ? &*w.bias_hh : nullptr, d == 1);
                    outputs.push_back(std::move(r.output));
                    last_h.push_back(r.hidden.unsqueeze(0));
                    if (cell == rnn_cell::lstm) last_c.push_back(r.cell.unsqueeze(0));
                }
                seq = dirs == 1 ? outputs[0] : cognitive::cat(outputs, 2);
                if (opt.dropout != 0.0 && l + 1 < layers) seq = functional::dropout(seq, opt.dropout, opt.training);
            }

            const auto finish_state = [&](const std::vector<tensor<T>>& parts) {
                if (parts.empty()) return tensor<T>::zeros({0});
                tensor<T> s = parts.size() == 1 ? parts[0] : cognitive::cat(parts, 0);
                return batched ? s : s.squeeze(1);
            };
            if (opt.batch_first) seq = seq.transpose(0, 1).copy();   // contiguous, so it can be reshaped
            if (!batched) seq = seq.squeeze(opt.batch_first ? 0 : 1);
            return {seq, finish_state(last_h), finish_state(last_c)};
        }

        inline rnn_cell elman_cell(const rnn_options& opt) {
            return opt.nonlinearity == nonlinearity::relu ? rnn_cell::relu : rnn_cell::tanh;
        }
    }

    /// Elman RNN, zero initial state.
    template<backend::selector B = backend::automatic, typename T>
    rnn_result<T> rnn(const tensor<T>& x, const std::vector<rnn_weights<T>>& weights, const rnn_options& opt = {}) {
        auto r = detail::recurrent<B, T>(detail::elman_cell(opt), x, nullptr, nullptr, weights, opt, "rnn()");
        return {std::move(r.output), std::move(r.hidden)};
    }

    template<backend::selector B = backend::automatic, typename T>
    rnn_result<T> rnn(const tensor<T>& x, const tensor<T>& h0, const std::vector<rnn_weights<T>>& weights,
                      const rnn_options& opt = {}) {
        auto r = detail::recurrent<B, T>(detail::elman_cell(opt), x, &h0, nullptr, weights, opt, "rnn()");
        return {std::move(r.output), std::move(r.hidden)};
    }

    template<backend::selector B = backend::automatic, typename T>
    lstm_result<T> lstm(const tensor<T>& x, const std::vector<rnn_weights<T>>& weights, const rnn_options& opt = {}) {
        return detail::recurrent<B, T>(rnn_cell::lstm, x, nullptr, nullptr, weights, opt, "lstm()");
    }

    template<backend::selector B = backend::automatic, typename T>
    lstm_result<T> lstm(const tensor<T>& x, const tensor<T>& h0, const tensor<T>& c0,
                        const std::vector<rnn_weights<T>>& weights, const rnn_options& opt = {}) {
        return detail::recurrent<B, T>(rnn_cell::lstm, x, &h0, &c0, weights, opt, "lstm()");
    }

    template<backend::selector B = backend::automatic, typename T>
    rnn_result<T> gru(const tensor<T>& x, const std::vector<rnn_weights<T>>& weights, const rnn_options& opt = {}) {
        auto r = detail::recurrent<B, T>(rnn_cell::gru, x, nullptr, nullptr, weights, opt, "gru()");
        return {std::move(r.output), std::move(r.hidden)};
    }

    template<backend::selector B = backend::automatic, typename T>
    rnn_result<T> gru(const tensor<T>& x, const tensor<T>& h0, const std::vector<rnn_weights<T>>& weights,
                      const rnn_options& opt = {}) {
        auto r = detail::recurrent<B, T>(rnn_cell::gru, x, &h0, nullptr, weights, opt, "gru()");
        return {std::move(r.output), std::move(r.hidden)};
    }
}
