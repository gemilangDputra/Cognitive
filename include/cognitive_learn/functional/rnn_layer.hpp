#pragma once

#include <cognitive_learn/module.hpp>

/**
 * @file rnn.hpp
 * @brief `rnn_layer`: one recurrent layer (Elman, LSTM or GRU) in one direction, with autograd.
 *
 *     auto r = cognitive::rnn_layer(rnn_cell::lstm, x, h0, &c0, w_ih, w_hh, &b_ih, &b_hh);
 *     // x {steps, batch, input}, h0 and c0 {batch, hidden}, w_ih {4 * hidden, input}, w_hh {4 * hidden, hidden}
 *     // r.output {steps, batch, hidden}, r.hidden and r.cell {batch, hidden}
 *
 * Equations (s = sigmoid, * = element-wise; gates are stacked in this order along the first weight dimension):
 *     tanh, relu   h' = act(W x + b_ih + U h + b_hh)
 *     lstm         i, f, o = s(...), g = tanh(...)          (order i, f, g, o)
 *                  c' = f * c + i * g,   h' = o * tanh(c')
 *     gru          r, z = s(...)                             (order r, z, n)
 *                  n = tanh(W_n x + b_in + r * (U_n h + b_hn)),   h' = (1 - z) * n + z * h
 *
 * Backends: `automatic` (oneDNN for float layers that are large enough, else native), `native`, `onednn`
 * (strict). See kernel/dispatch/rnn_dispatch.hpp. Stacked, bidirectional layers are in
 * cognitive_learn/functional/rnn.hpp. The gradients are not differentiable themselves.
 */

#include <array>
#include <concepts>
#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <cognitive/autograd/record.hpp>
#include <cognitive_learn/kernel/dispatch/rnn_dispatch.hpp>
#include <cognitive/geometry/text.hpp>
#include <cognitive/log/report.hpp>
#include <cognitive/kernel/native/elementwise.hpp>      // detail::packed
#include <cognitive_learn/functional/rnn_plan.hpp>
#include <cognitive/tensor/core.hpp>

namespace cognitive {
    template<class T, device::kind V = device::kind::cpu>
    struct rnn_layer_result {
        tensor<T, V> output;   ///< {steps, batch, hidden}
        tensor<T, V> hidden;   ///< {batch, hidden} after the last step read
        tensor<T, V> cell;     ///< LSTM cell state {batch, hidden}; empty {0} for the other cells
    };

    /**
     * @param c0      LSTM only (required there)
     * @param bias_ih `{gates * hidden}` or null
     * @param bias_hh `{gates * hidden}` or null
     * @param reverse read the steps from last to first
     */
    template<backend::selector B = backend::automatic, typename T> requires std::floating_point<T>
    rnn_layer_result<T> rnn_layer(rnn_cell cell, const tensor<T>& x, const tensor<T>& h0, const tensor<T>* c0,
                                  const tensor<T>& weight_ih, const tensor<T>& weight_hh,
                                  const tensor<T>* bias_ih = nullptr, const tensor<T>* bias_hh = nullptr,
                                  bool reverse = false) {
        constexpr const char* where = "rnn_layer()";
        const auto fail = [&](const std::string& why) { log::raise<log::code::rnn_invalid>(where, why); };
        const auto require = [&](const tensor<T>& t, const shape_t& expected, const char* name) {
            if (t.shape() != expected) {
                fail(std::string(name) + " must have shape " + shape_text(expected) + " but has " + shape_text(t.shape()));
            }
        };

        detail::rnn_plan p;
        p.cell = cell;
        p.reverse = reverse;
        if (x.ndim() != 3) fail("the input needs {steps, batch, input}");
        p.steps = x.shape()[0];
        p.batch = x.shape()[1];
        p.input = x.shape()[2];
        if (weight_hh.ndim() != 2) fail("weight_hh needs {gates * hidden, hidden}");
        p.hidden = weight_hh.shape()[1];
        if (p.steps == 0 || p.input == 0 || p.hidden == 0) fail("steps, input and hidden sizes must be at least 1");
        const std::size_t G = p.gates(), H = p.hidden, N = p.batch;
        require(weight_ih, shape_t{G * H, p.input}, "weight_ih");
        require(weight_hh, shape_t{G * H, H}, "weight_hh");
        require(h0, shape_t{N, H}, "h0");
        if (p.has_cell_state()) {
            if (!c0) fail("an LSTM needs a cell state c0");
            require(*c0, shape_t{N, H}, "c0");
        }
        if (bias_ih) require(*bias_ih, shape_t{G * H}, "bias_ih");
        if (bias_hh) require(*bias_hh, shape_t{G * H}, "bias_hh");

        // Both biases folded into the parts the kernels use (rnn_plan.hpp).
        std::vector<T> bias(p.bias_parts() * H, T{});
        const auto fold_bias = [&](const tensor<T>* b, bool hidden_side) {
            if (!b) return;
            const tensor<T> pb = detail::packed(*b);
            const auto read = pb.request_read();
            const T* v = read.data() + pb.offset();
            for (std::size_t i = 0; i < G * H; ++i) {
                const bool separate = cell == rnn_cell::gru && hidden_side && i >= 2 * H;
                bias[separate ? i + H : i] += v[i];
            }
        };
        fold_bias(bias_ih, false);
        fold_bias(bias_hh, true);

        const tensor<T> px = detail::packed(x), ph = detail::packed(h0), pw = detail::packed(weight_ih),
                        pu = detail::packed(weight_hh);
        const tensor<T> pc = p.has_cell_state() ? detail::packed(*c0) : tensor<T>::zeros({0});

        // One flat result {output, hidden, cell}, so that a single graph node serves all three.
        const std::size_t ny = p.steps * N * H, nh = N * H, nc = p.has_cell_state() ? N * H : 0;
        tensor<T> flat = tensor<T>::empty({ny + nh + nc});

        const bool needs = autograd::is_grad_enabled() &&
            (x.requires_grad() || h0.requires_grad() || (p.has_cell_state() && c0->requires_grad()) ||
             weight_ih.requires_grad() || weight_hh.requires_grad() || (bias_ih && bias_ih->requires_grad()) ||
             (bias_hh && bias_hh->requires_grad()));
        bool used_onednn = false;
        std::shared_ptr<void> state;
        if (flat.size() > 0) {
            const auto rx = px.request_read();
            const auto rh = ph.request_read();
            const auto rc = pc.request_read();
            const auto rw = pw.request_read();
            const auto ru = pu.request_read();
            auto write = flat.request_write();
            T* out = write.data();
            used_onednn = backend::run_rnn_forward<B>(p, rx.data() + px.offset(), rh.data() + ph.offset(),
                nc ? rc.data() + pc.offset() : nullptr, rw.data() + pw.offset(), ru.data() + pu.offset(), bias.data(),
                out, out + ny, nc ? out + ny + nh : nullptr, needs, state, where);
        }

        if (needs && flat.size() > 0) {
            // Inputs that exist, in a fixed order; `slot` says what each one is.
            std::vector<const tensor<T>*> inputs{&x, &h0, &weight_ih, &weight_hh};
            std::vector<int> slot{0, 1, 2, 3};
            const auto add = [&](const tensor<T>* t, int s) {
                if (t) { inputs.push_back(t); slot.push_back(s); }
            };
            add(p.has_cell_state() ? c0 : nullptr, 4);
            add(bias_ih, 5);
            add(bias_hh, 6);
            autograd::record(flat, "Rnn", std::span<const tensor<T>* const>(inputs),
                {&x, &h0, p.has_cell_state() ? c0 : nullptr, &weight_ih, &weight_hh, bias_ih, bias_hh},
                [p, slot, ny, nh, nc, used_onednn, state, bias, xd = px.detach(), hd = ph.detach(), cd = pc.detach(),
                 wd = pw.detach(), ud = pu.detach()](const tensor<T>& g) {
                    const std::size_t G = p.gates(), H = p.hidden;
                    const tensor<T> pg = detail::packed(g);
                    tensor<T> gx = tensor<T>::zeros(xd.shape()), gh = tensor<T>::zeros(hd.shape()),
                              gc = tensor<T>::zeros(cd.shape()), gw = tensor<T>::zeros(wd.shape()),
                              gu = tensor<T>::zeros(ud.shape());
                    std::vector<T> gb(p.bias_parts() * H, T{});
                    {
                        const auto rx = xd.request_read();
                        const auto rh = hd.request_read();
                        const auto rc = cd.request_read();
                        const auto rw = wd.request_read();
                        const auto ru = ud.request_read();
                        const auto rg = pg.request_read();
                        auto ox = gx.request_write();
                        auto oh = gh.request_write();
                        auto oc = gc.request_write();
                        auto ow = gw.request_write();
                        auto ou = gu.request_write();
                        const T* grad = rg.data() + pg.offset();
                        backend::run_rnn_backward(p, rx.data() + xd.offset(), rh.data() + hd.offset(),
                            nc ? rc.data() + cd.offset() : nullptr, rw.data() + wd.offset(), ru.data() + ud.offset(),
                            bias.data(), grad, grad + ny, nc ? grad + ny + nh : nullptr, ox.data(), oh.data(),
                            nc ? oc.data() : nullptr, ow.data(), ou.data(), gb.data(), used_onednn, state,
                            "rnn_layer()");
                    }
                    const auto bias_grad = [&](bool hidden_side) {
                        std::vector<T> v(G * H);
                        for (std::size_t i = 0; i < G * H; ++i) {
                            v[i] = gb[p.cell == rnn_cell::gru && hidden_side && i >= 2 * H ? i + H : i];
                        }
                        return tensor<T>::from_flat({G * H}, v);
                    };
                    autograd::grad_list<T> r;
                    r.reserve(slot.size());
                    for (int s : slot) {
                        switch (s) {
                            case 0: r.emplace_back(gx); break;
                            case 1: r.emplace_back(gh); break;
                            case 2: r.emplace_back(gw); break;
                            case 3: r.emplace_back(gu); break;
                            case 4: r.emplace_back(gc); break;
                            default: r.emplace_back(bias_grad(s == 6)); break;
                        }
                    }
                    return r;
                });
        }

        const auto i = [](std::size_t v) { return static_cast<std::ptrdiff_t>(v); };
        rnn_layer_result<T> result{
            flat.slice(0, std::size_t{0}, ny).reshape({i(p.steps), i(N), i(H)}),
            flat.slice(0, ny, ny + nh).reshape({i(N), i(H)}),
            nc ? flat.slice(0, ny + nh, ny + nh + nc).reshape({i(N), i(H)}) : tensor<T>::zeros({0})};
        return result;
    }
}

#include <cognitive_learn/kernel/opencl/rnn.hpp>
