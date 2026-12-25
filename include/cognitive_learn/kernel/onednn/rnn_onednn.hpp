#pragma once

#include <cognitive_learn/module.hpp>

/**
 * @file rnn_onednn.hpp
 * @brief Recurrent layers on oneDNN (`float` only): vanilla RNN, LSTM and linear-before-reset GRU, forward and backward.
 *
 * Only compiled when `COGNITIVE_HAS_ONEDNN` is set. One call is one layer in one direction (see
 * functional/rnn_plan.hpp). The caller's weights are {gates * hidden, input}; they are rearranged into oneDNN's
 * `ldigo` layout (and its GRU gate order u, r, n) and reordered when the primitive prefers another one.
 * A training forward keeps the workspace and its results, which the backward reads. The weight gradients are
 * requested in plain `ldigo`. Every function returns `false` when oneDNN has no implementation for the call.
 */

#include <algorithm>
#include <cstddef>
#include <memory>
#include <new>
#include <string>
#include <vector>

#include <cognitive/kernel/onednn/onednn.hpp>
#include <cognitive_learn/functional/rnn_plan.hpp>

namespace cognitive::backend {
#if COGNITIVE_HAS_ONEDNN
    namespace detail_rnn_onednn {
        using cognitive::detail::rnn_plan;
        using namespace detail_onednn;
        using dt = dnnl::memory::data_type;
        using tag = dnnl::memory::format_tag;
        using desc = dnnl::memory::desc;

        struct descs {
            desc src, state, weights_in, weights_rec, bias, dst;          // as handed to the primitive descriptor
            desc plain_in, plain_rec;                                     // ldigo, what we fill
        };

        inline descs make_descs(const rnn_plan& p) {
            const auto i = [](std::size_t v) { return static_cast<std::int64_t>(v); };
            const std::int64_t T = i(p.steps), N = i(p.batch), I = i(p.input), H = i(p.hidden), G = i(p.gates());
            descs d;
            d.src = {{T, N, I}, dt::f32, tag::tnc};
            d.dst = {{T, N, H}, dt::f32, tag::tnc};
            d.state = {{1, 1, N, H}, dt::f32, tag::ldnc};
            d.weights_in = {{1, 1, I, G, H}, dt::f32, tag::any};
            d.weights_rec = {{1, 1, H, G, H}, dt::f32, tag::any};
            d.bias = {{1, 1, i(p.bias_parts()), H}, dt::f32, tag::ldgo};
            d.plain_in = {{1, 1, I, G, H}, dt::f32, tag::ldigo};
            d.plain_rec = {{1, 1, H, G, H}, dt::f32, tag::ldigo};
            return d;
        }

        inline dnnl::rnn_direction direction_of(const rnn_plan& p) {
            return p.reverse ? dnnl::rnn_direction::unidirectional_right2left
                             : dnnl::rnn_direction::unidirectional_left2right;
        }

        inline std::string key_of(const char* name, const rnn_plan& p) {
            std::string key = name;
            for (std::size_t v : {static_cast<std::size_t>(p.cell), p.steps, p.batch, p.input, p.hidden,
                                  static_cast<std::size_t>(p.reverse)}) {
                append(key, static_cast<std::int64_t>(v));
            }
            return key;
        }

        /// Our gate index of oneDNN gate `g` (oneDNN's GRU order is update, reset, new).
        inline std::size_t gate_of(const rnn_plan& p, std::size_t g) {
            return p.cell == rnn_cell::gru && g < 2 ? 1 - g : g;
        }

        /// {gates * hidden, cols} -> ldigo {cols, gates, hidden}; `back` goes the other way.
        inline void shuffle_weights(const rnn_plan& p, std::size_t cols, const float* from, float* to, bool back) {
            const std::size_t G = p.gates(), H = p.hidden;
            for (std::size_t c = 0; c < cols; ++c)
            for (std::size_t g = 0; g < G; ++g)
            for (std::size_t o = 0; o < H; ++o) {
                const std::size_t ours = (gate_of(p, g) * H + o) * cols + c;
                const std::size_t theirs = (c * G + g) * H + o;
                if (back) to[ours] = from[theirs];
                else to[theirs] = from[ours];
            }
        }

        /// The bias parts follow the gate order; the GRU's fourth part (hidden term) stays last. Its own inverse.
        inline void shuffle_bias(const rnn_plan& p, const float* from, float* to) {
            const std::size_t H = p.hidden;
            for (std::size_t g = 0; g < p.bias_parts(); ++g) {
                std::copy_n(from + gate_of(p, g) * H, H, to + g * H);
            }
        }

        inline bool is_lstm(const rnn_plan& p) { return p.cell == rnn_cell::lstm; }
        inline bool is_gru(const rnn_plan& p) { return p.cell == rnn_cell::gru; }
        inline dnnl::algorithm activation_of(const rnn_plan& p) {
            return p.cell == rnn_cell::relu ? dnnl::algorithm::eltwise_relu : dnnl::algorithm::eltwise_tanh;
        }

        /// What a training forward leaves for its backward.
        struct kept {
            dnnl::memory workspace;
            std::vector<float> y, ht, ct;
        };

        struct forward_setup {
            dnnl::primitive prim;
            desc weights_in, weights_rec, workspace;
        };

        template<class PD>
        forward_setup finish_forward(const PD& pd) {
            using prim_type = std::conditional_t<std::is_same_v<PD, dnnl::lstm_forward::primitive_desc>, dnnl::lstm_forward,
                              std::conditional_t<std::is_same_v<PD, dnnl::lbr_gru_forward::primitive_desc>,
                                                 dnnl::lbr_gru_forward, dnnl::vanilla_rnn_forward>>;
            return {prim_type(pd), pd.weights_layer_desc(), pd.weights_iter_desc(), pd.workspace_desc()};
        }

        inline dnnl::lstm_forward::primitive_desc lstm_pd(const descs& d, const rnn_plan& p, dnnl::prop_kind kind) {
            return {engine(), kind, direction_of(p), d.src, d.state, d.state, d.weights_in, d.weights_rec, d.bias,
                    d.dst, d.state, d.state};
        }
        inline dnnl::lbr_gru_forward::primitive_desc gru_pd(const descs& d, const rnn_plan& p, dnnl::prop_kind kind) {
            return {engine(), kind, direction_of(p), d.src, d.state, d.weights_in, d.weights_rec, d.bias, d.dst, d.state};
        }
        inline dnnl::vanilla_rnn_forward::primitive_desc elman_pd(const descs& d, const rnn_plan& p, dnnl::prop_kind kind) {
            return {engine(), kind, activation_of(p), direction_of(p), d.src, d.state, d.weights_in, d.weights_rec,
                    d.bias, d.dst, d.state};
        }

        /// Plain weights in memory of the layout the primitive wants (reordered only when it differs).
        inline dnnl::memory weights_memory(const desc& plain, const desc& wanted, std::vector<float>& data) {
            dnnl::memory source(plain, engine(), data.data());
            if (wanted == plain) return source;
            dnnl::memory target(wanted, engine());
            dnnl::reorder(source, target).execute(stream(), source, target);
            return target;
        }

        struct operands {
            std::vector<float> w, u, b;
        };

        inline operands arrange(const rnn_plan& p, const float* w, const float* u, const float* bias) {
            operands o;
            o.w.resize(p.gates() * p.hidden * p.input);
            o.u.resize(p.gates() * p.hidden * p.hidden);
            o.b.resize(p.bias_parts() * p.hidden);
            shuffle_weights(p, p.input, w, o.w.data(), false);
            shuffle_weights(p, p.hidden, u, o.u.data(), false);
            shuffle_bias(p, bias, o.b.data());
            return o;
        }
    }

    inline bool rnn_forward_onednn(const cognitive::detail::rnn_plan& p, const float* x, const float* h0,
                                   const float* c0, const float* w, const float* u, const float* bias, float* y,
                                   float* ht, float* ct, bool training, std::shared_ptr<void>& state) noexcept {
        using namespace detail_rnn_onednn;
        if (p.steps == 0 || p.batch == 0 || p.input == 0 || p.hidden == 0) return false;
        try {
            const descs d = make_descs(p);
            const auto kind = training ? dnnl::prop_kind::forward_training : dnnl::prop_kind::forward_inference;
            auto& setup = cached<forward_setup>(key_of(training ? "rnn:train:" : "rnn:infer:", p), [&] {
                if (is_lstm(p)) return finish_forward(lstm_pd(d, p, kind));
                if (is_gru(p)) return finish_forward(gru_pd(d, p, kind));
                return finish_forward(elman_pd(d, p, kind));
            });
            operands o = arrange(p, w, u, bias);
            dnnl::memory wm = weights_memory(d.plain_in, setup.weights_in, o.w);
            dnnl::memory um = weights_memory(d.plain_rec, setup.weights_rec, o.u);
            dnnl::memory bm(d.bias, engine(), o.b.data());
            dnnl::memory xm(d.src, engine(), const_cast<float*>(x));
            dnnl::memory hm(d.state, engine(), const_cast<float*>(h0));
            dnnl::memory ym(d.dst, engine(), y);
            dnnl::memory htm(d.state, engine(), ht);
            std::unordered_map<int, dnnl::memory> args{
                {DNNL_ARG_SRC_LAYER, xm}, {DNNL_ARG_SRC_ITER, hm}, {DNNL_ARG_WEIGHTS_LAYER, wm},
                {DNNL_ARG_WEIGHTS_ITER, um}, {DNNL_ARG_BIAS, bm}, {DNNL_ARG_DST_LAYER, ym}, {DNNL_ARG_DST_ITER, htm}};
            if (is_lstm(p)) {
                args.emplace(DNNL_ARG_SRC_ITER_C, dnnl::memory(d.state, engine(), const_cast<float*>(c0)));
                args.emplace(DNNL_ARG_DST_ITER_C, dnnl::memory(d.state, engine(), ct));
            }
            std::shared_ptr<kept> keep;
            if (training) {
                keep = std::make_shared<kept>();
                keep->workspace = dnnl::memory(setup.workspace, engine());
                args.emplace(DNNL_ARG_WORKSPACE, keep->workspace);
            }
            setup.prim.execute(stream(), args);
            stream().wait();
            if (keep) {
                keep->y.assign(y, y + p.steps * p.batch * p.hidden);
                keep->ht.assign(ht, ht + p.batch * p.hidden);
                if (is_lstm(p)) keep->ct.assign(ct, ct + p.batch * p.hidden);
            }
            state = keep;
            return true;
        } catch (const dnnl::error&) {
            return false;
        } catch (const std::bad_alloc&) {
            return false;
        }
    }

    /// Gradients of one layer; `state` is what the training forward handed back (`kept`).
    inline bool rnn_backward_onednn(const cognitive::detail::rnn_plan& p, const float* x, const float* h0,
                                    const float* c0, const float* w, const float* u, const float* bias,
                                    const float* gy, const float* ght, const float* gct, float* gx, float* gh0,
                                    float* gc0, float* gw, float* gu, float* gb,
                                    const std::shared_ptr<void>& state) noexcept {
        using namespace detail_rnn_onednn;
        if (!state) return false;
        try {
            const descs d = make_descs(p);
            struct backward_setup {
                dnnl::primitive prim;
                desc weights_in, weights_rec;
            };
            auto& setup = cached<backward_setup>(key_of("rnn:bwd:", p), [&]() -> backward_setup {
                const auto train = dnnl::prop_kind::forward_training;
                const auto back = dnnl::prop_kind::backward;
                const auto make = [](auto prim, const auto& pd) -> backward_setup {
                    return {prim, pd.weights_layer_desc(), pd.weights_iter_desc()};
                };
                if (is_lstm(p)) {
                    const dnnl::lstm_backward::primitive_desc pd(engine(), back, direction_of(p), d.src, d.state, d.state,
                        d.weights_in, d.weights_rec, d.bias, d.dst, d.state, d.state, d.src, d.state, d.state,
                        d.plain_in, d.plain_rec, d.bias, d.dst, d.state, d.state, lstm_pd(d, p, train));
                    return make(dnnl::lstm_backward(pd), pd);
                }
                if (is_gru(p)) {
                    const dnnl::lbr_gru_backward::primitive_desc pd(engine(), back, direction_of(p), d.src, d.state,
                        d.weights_in, d.weights_rec, d.bias, d.dst, d.state, d.src, d.state, d.plain_in,
                        d.plain_rec, d.bias, d.dst, d.state, gru_pd(d, p, train));
                    return make(dnnl::lbr_gru_backward(pd), pd);
                }
                const dnnl::vanilla_rnn_backward::primitive_desc pd(engine(), back, activation_of(p), direction_of(p),
                    d.src, d.state, d.weights_in, d.weights_rec, d.bias, d.dst, d.state, d.src, d.state, d.plain_in,
                    d.plain_rec, d.bias, d.dst, d.state, elman_pd(d, p, train));
                return make(dnnl::vanilla_rnn_backward(pd), pd);
            });

            operands o = arrange(p, w, u, bias);
            std::vector<float> dw(o.w.size()), du(o.u.size()), db(o.b.size());
            dnnl::memory wm = weights_memory(d.plain_in, setup.weights_in, o.w);
            dnnl::memory um = weights_memory(d.plain_rec, setup.weights_rec, o.u);
            dnnl::memory bm(d.bias, engine(), o.b.data());
            dnnl::memory xm(d.src, engine(), const_cast<float*>(x));
            dnnl::memory hm(d.state, engine(), const_cast<float*>(h0));
            kept& keep = *static_cast<kept*>(state.get());
            dnnl::memory ym(d.dst, engine(), keep.y.data()), htm(d.state, engine(), keep.ht.data());
            dnnl::memory gym(d.dst, engine(), const_cast<float*>(gy));
            dnnl::memory ghtm(d.state, engine(), const_cast<float*>(ght));
            dnnl::memory gxm(d.src, engine(), gx);
            dnnl::memory gh0m(d.state, engine(), gh0);
            dnnl::memory dwm(d.plain_in, engine(), dw.data());
            dnnl::memory dum(d.plain_rec, engine(), du.data());
            dnnl::memory dbm(d.bias, engine(), db.data());
            std::unordered_map<int, dnnl::memory> args{
                {DNNL_ARG_SRC_LAYER, xm}, {DNNL_ARG_SRC_ITER, hm}, {DNNL_ARG_WEIGHTS_LAYER, wm},
                {DNNL_ARG_WEIGHTS_ITER, um}, {DNNL_ARG_BIAS, bm}, {DNNL_ARG_DST_LAYER, ym},
                {DNNL_ARG_DST_ITER, htm}, {DNNL_ARG_DIFF_DST_LAYER, gym}, {DNNL_ARG_DIFF_DST_ITER, ghtm},
                {DNNL_ARG_DIFF_SRC_LAYER, gxm}, {DNNL_ARG_DIFF_SRC_ITER, gh0m}, {DNNL_ARG_DIFF_WEIGHTS_LAYER, dwm},
                {DNNL_ARG_DIFF_WEIGHTS_ITER, dum}, {DNNL_ARG_DIFF_BIAS, dbm},
                {DNNL_ARG_WORKSPACE, keep.workspace}};
            if (is_lstm(p)) {
                args.emplace(DNNL_ARG_SRC_ITER_C, dnnl::memory(d.state, engine(), const_cast<float*>(c0)));
                args.emplace(DNNL_ARG_DST_ITER_C, dnnl::memory(d.state, engine(), keep.ct.data()));
                args.emplace(DNNL_ARG_DIFF_DST_ITER_C, dnnl::memory(d.state, engine(), const_cast<float*>(gct)));
                args.emplace(DNNL_ARG_DIFF_SRC_ITER_C, dnnl::memory(d.state, engine(), gc0));
            }
            setup.prim.execute(stream(), args);
            stream().wait();

            shuffle_weights(p, p.input, dw.data(), gw, true);
            shuffle_weights(p, p.hidden, du.data(), gu, true);
            shuffle_bias(p, db.data(), gb);
            return true;
        } catch (const dnnl::error&) {
            return false;
        } catch (const std::bad_alloc&) {
            return false;
        }
    }
#endif
}
