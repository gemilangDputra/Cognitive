#pragma once

#include <cognitive_learn/module.hpp>

/**
 * @file rnn_native.hpp
 * @brief Built-in recurrent kernels: forward, and backpropagation through time. See rnn_plan.hpp for the layout.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include <cognitive_learn/functional/rnn_plan.hpp>

namespace cognitive::detail {
    /// What the forward pass keeps for the backward pass: activated gates {steps, batch, 4 * hidden} (LSTM: i, f, g, o;
    /// GRU: r, z, n, hidden term of n) and the LSTM cell states {steps, batch, hidden}.
    template<class T>
    struct rnn_trace {
        std::vector<T> gates, cells;
    };

    template<class T>
    T rnn_sigmoid(T v) { return T{1} / (T{1} + std::exp(-v)); }

    /// `y` {steps, batch, hidden}, `ht` and `ct` {batch, hidden} (`c0`, `ct` only for LSTM).
    template<class T>
    void rnn_forward_native(const rnn_plan& p, const T* x, const T* h0, const T* c0, const T* w, const T* u,
                            const T* bias, T* y, T* ht, T* ct, rnn_trace<T>* trace = nullptr) {
        const std::size_t I = p.input, H = p.hidden, G = p.gates();
        std::vector<T> h(h0, h0 + p.batch * H), c;
        if (p.has_cell_state()) c.assign(c0, c0 + p.batch * H);
        if (trace) {
            trace->gates.assign(G > 1 ? p.steps * p.batch * 4 * H : 0, T{});
            trace->cells.assign(p.has_cell_state() ? p.steps * p.batch * H : 0, T{});
        }
        // a = W x + U h for every gate row; `hidden_term` keeps U h of the GRU candidate apart.
        std::vector<T> a(G * H), hidden_term(H);
        for (std::size_t k = 0; k < p.steps; ++k) {
            const std::size_t s = p.reverse ? p.steps - 1 - k : k;
            for (std::size_t n = 0; n < p.batch; ++n) {
                const T* xs = x + (s * p.batch + n) * I;
                T* hn = h.data() + n * H;
                for (std::size_t r = 0; r < G * H; ++r) {
                    T in{}, rec{};
                    for (std::size_t j = 0; j < I; ++j) in += w[r * I + j] * xs[j];
                    for (std::size_t j = 0; j < H; ++j) rec += u[r * H + j] * hn[j];
                    if (p.cell == rnn_cell::gru && r >= 2 * H) {
                        a[r] = in + bias[r];
                        hidden_term[r - 2 * H] = rec + bias[r + H];
                    } else {
                        a[r] = in + rec + bias[r];
                    }
                }
                T* keep = trace && G > 1 ? trace->gates.data() + (s * p.batch + n) * 4 * H : nullptr;
                for (std::size_t i = 0; i < H; ++i) {
                    switch (p.cell) {
                        case rnn_cell::tanh: hn[i] = std::tanh(a[i]); break;
                        case rnn_cell::relu: hn[i] = a[i] < T{0} ? T{0} : a[i]; break;
                        case rnn_cell::lstm: {
                            const T in = rnn_sigmoid(a[i]), f = rnn_sigmoid(a[H + i]), g = std::tanh(a[2 * H + i]),
                                    o = rnn_sigmoid(a[3 * H + i]);
                            T& cell = c[n * H + i];
                            cell = f * cell + in * g;
                            hn[i] = o * std::tanh(cell);
                            if (keep) {
                                keep[i] = in; keep[H + i] = f; keep[2 * H + i] = g; keep[3 * H + i] = o;
                                trace->cells[(s * p.batch + n) * H + i] = cell;
                            }
                            break;
                        }
                        case rnn_cell::gru: {
                            const T r = rnn_sigmoid(a[i]), z = rnn_sigmoid(a[H + i]);
                            const T cand = std::tanh(a[2 * H + i] + r * hidden_term[i]);
                            hn[i] = (T{1} - z) * cand + z * hn[i];
                            if (keep) { keep[i] = r; keep[H + i] = z; keep[2 * H + i] = cand; keep[3 * H + i] = hidden_term[i]; }
                            break;
                        }
                    }
                    y[(s * p.batch + n) * H + i] = hn[i];
                }
            }
        }
        std::copy(h.begin(), h.end(), ht);
        if (p.has_cell_state()) std::copy(c.begin(), c.end(), ct);
    }

    /**
     * Backpropagation through time. `gy`, `ght`, `gct` are the gradients of the outputs; every `gx`...`gb`
     * array is overwritten.
     */
    template<class T>
    void rnn_backward_native(const rnn_plan& p, const T* x, const T* h0, const T* c0, const T* w, const T* u,
                             const T* bias, const T* gy, const T* ght, const T* gct, T* gx, T* gh0, T* gc0, T* gw,
                             T* gu, T* gb) {
        const std::size_t I = p.input, H = p.hidden, G = p.gates(), N = p.batch;
        std::vector<T> y(p.steps * N * H), ht(N * H), ct(p.has_cell_state() ? N * H : 0);
        rnn_trace<T> trace;
        rnn_forward_native(p, x, h0, c0, w, u, bias, y.data(), ht.data(), ct.data(), &trace);

        std::fill(gx, gx + p.steps * N * I, T{});
        std::fill(gw, gw + G * H * I, T{});
        std::fill(gu, gu + G * H * H, T{});
        std::fill(gb, gb + p.bias_parts() * H, T{});

        std::vector<T> dh(ght, ght + N * H), dc;
        if (p.has_cell_state()) dc.assign(gct, gct + N * H);
        // Gradients of the gate pre-activations: `da` goes to W and the input, `du` to U and the previous hidden.
        std::vector<T> da(G * H), du(G * H), carry(H);
        for (std::size_t k = p.steps; k-- > 0;) {
            const std::size_t s = p.reverse ? p.steps - 1 - k : k;
            for (std::size_t n = 0; n < N; ++n) {
                const T* xs = x + (s * N + n) * I;
                const T* h_prev = k == 0 ? h0 + n * H : y.data() + ((p.reverse ? s + 1 : s - 1) * N + n) * H;
                const T* keep = G > 1 ? trace.gates.data() + (s * N + n) * 4 * H : nullptr;
                for (std::size_t i = 0; i < H; ++i) {
                    const T d = dh[n * H + i] + gy[(s * N + n) * H + i];
                    carry[i] = T{};
                    switch (p.cell) {
                        case rnn_cell::tanh: {
                            const T h = y[(s * N + n) * H + i];
                            da[i] = du[i] = d * (T{1} - h * h);
                            break;
                        }
                        case rnn_cell::relu:
                            da[i] = du[i] = T{0} < y[(s * N + n) * H + i] ? d : T{};
                            break;
                        case rnn_cell::lstm: {
                            const T in = keep[i], f = keep[H + i], g = keep[2 * H + i], o = keep[3 * H + i];
                            const T t = std::tanh(trace.cells[(s * N + n) * H + i]);
                            const T c_prev = k == 0 ? c0[n * H + i]
                                                    : trace.cells[((p.reverse ? s + 1 : s - 1) * N + n) * H + i];
                            const T total = dc[n * H + i] + d * o * (T{1} - t * t);
                            da[i] = total * g * in * (T{1} - in);
                            da[H + i] = total * c_prev * f * (T{1} - f);
                            da[2 * H + i] = total * in * (T{1} - g * g);
                            da[3 * H + i] = d * t * o * (T{1} - o);
                            for (std::size_t q = 0; q < 4; ++q) du[q * H + i] = da[q * H + i];
                            dc[n * H + i] = total * f;
                            break;
                        }
                        case rnn_cell::gru: {
                            const T r = keep[i], z = keep[H + i], cand = keep[2 * H + i], term = keep[3 * H + i];
                            const T dn = d * (T{1} - z) * (T{1} - cand * cand);
                            da[i] = du[i] = dn * term * r * (T{1} - r);
                            da[H + i] = du[H + i] = d * (h_prev[i] - cand) * z * (T{1} - z);
                            da[2 * H + i] = dn;
                            du[2 * H + i] = dn * r;
                            carry[i] = d * z;
                            break;
                        }
                    }
                }
                for (std::size_t r = 0; r < G * H; ++r) {
                    for (std::size_t j = 0; j < I; ++j) {
                        gw[r * I + j] += da[r] * xs[j];
                        gx[(s * N + n) * I + j] += w[r * I + j] * da[r];
                    }
                    for (std::size_t j = 0; j < H; ++j) {
                        gu[r * H + j] += du[r] * h_prev[j];
                        carry[j] += u[r * H + j] * du[r];
                    }
                    gb[r] += da[r];
                    if (p.cell == rnn_cell::gru && r >= 2 * H) gb[r + H] += du[r];
                }
                std::copy(carry.begin(), carry.end(), dh.begin() + static_cast<std::ptrdiff_t>(n * H));
            }
        }
        std::copy(dh.begin(), dh.end(), gh0);
        if (p.has_cell_state()) std::copy(dc.begin(), dc.end(), gc0);
    }
}
