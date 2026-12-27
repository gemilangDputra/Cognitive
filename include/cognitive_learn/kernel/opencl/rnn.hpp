#pragma once

/**
 * @file kernel/opencl/rnn.hpp
 * @brief `rnn_layer` on OpenCL tensors. It is made of tensor operations, so autograd is theirs.
 */

#include <cognitive_learn/functional/rnn_layer.hpp>
#if COGNITIVE_HAS_OPENCL

#include <cognitive/tensor/tensor_opencl.hpp>
#include <cognitive_learn/activation/relu.hpp>
#include <cognitive_learn/activation/sigmoid.hpp>
#include <cognitive_learn/activation/tanh.hpp>

#include <vector>

namespace cognitive {
    /// Same arguments and equations as the CPU `rnn_layer`; only `backend::automatic`.
    template<backend::selector B = backend::automatic, typename T> requires std::floating_point<T>
    rnn_layer_result<T, device::kind::opencl> rnn_layer(rnn_cell cell, const tensor<T, device::kind::opencl>& x,
            const tensor<T, device::kind::opencl>& h0, const tensor<T, device::kind::opencl>* c0,
            const tensor<T, device::kind::opencl>& weight_ih, const tensor<T, device::kind::opencl>& weight_hh,
            const tensor<T, device::kind::opencl>* bias_ih = nullptr,
            const tensor<T, device::kind::opencl>* bias_hh = nullptr, bool reverse = false) {
        using G = tensor<T, device::kind::opencl>;
        namespace A = cognitive::learn::activation;
        constexpr const char* where = "rnn_layer()";
        const auto fail = [&](const std::string& why) { log::raise<log::code::rnn_invalid>(where, why); };
        if constexpr (!std::same_as<B, backend::automatic>) {
            backend::detail_dispatch::unsupported<B>(where, "rnn", "OpenCL tensors take backend::automatic only");
        }
        const auto require = [&](const G& t, const shape_t& expected, const char* name) {
            if (t.shape() != expected) {
                fail(std::string(name) + " must have shape " + shape_text(expected) + " but has " + shape_text(t.shape()));
            }
        };
        if (x.ndim() != 3) fail("the input needs {steps, batch, input}");
        const std::size_t steps = x.shape()[0], N = x.shape()[1], input = x.shape()[2];
        if (weight_hh.ndim() != 2) fail("weight_hh needs {gates * hidden, hidden}");
        const std::size_t H = weight_hh.shape()[1];
        if (steps == 0 || input == 0 || H == 0) fail("steps, input and hidden sizes must be at least 1");
        const std::size_t gates = cell == rnn_cell::lstm ? 4 : cell == rnn_cell::gru ? 3 : 1;
        require(weight_ih, shape_t{gates * H, input}, "weight_ih");
        require(weight_hh, shape_t{gates * H, H}, "weight_hh");
        require(h0, shape_t{N, H}, "h0");
        if (cell == rnn_cell::lstm) {
            if (!c0) fail("an LSTM needs a cell state c0");
            require(*c0, shape_t{N, H}, "c0");
        }
        if (bias_ih) require(*bias_ih, shape_t{gates * H}, "bias_ih");
        if (bias_hh) require(*bias_hh, shape_t{gates * H}, "bias_hh");

        const G wt = weight_ih.transpose(0, 1), ut = weight_hh.transpose(0, 1);
        const auto gate = [&](const G& a, std::size_t g) { return a.slice(1, g * H, (g + 1) * H); };
        G h = h0, c = cell == rnn_cell::lstm ? *c0 : h0;
        std::vector<G> outputs(steps, h0);
        for (std::size_t k = 0; k < steps; ++k) {
            const std::size_t s = reverse ? steps - 1 - k : k;
            G in = x.select(0, static_cast<std::ptrdiff_t>(s)).matmul(wt);
            if (bias_ih) in = in + *bias_ih;
            G rec = h.matmul(ut);
            if (bias_hh) rec = rec + *bias_hh;
            switch (cell) {
                case rnn_cell::tanh: h = A::tanh(in + rec); break;
                case rnn_cell::relu: h = A::relu(in + rec); break;
                case rnn_cell::lstm: {
                    const G a = in + rec;
                    c = A::sigmoid(gate(a, 1)) * c + A::sigmoid(gate(a, 0)) * A::tanh(gate(a, 2));
                    h = A::sigmoid(gate(a, 3)) * A::tanh(c);
                    break;
                }
                case rnn_cell::gru: {
                    const G r = A::sigmoid(gate(in, 0) + gate(rec, 0)), z = A::sigmoid(gate(in, 1) + gate(rec, 1));
                    const G n = A::tanh(gate(in, 2) + r * gate(rec, 2));
                    h = n + z * (h - n);   // (1 - z) * n + z * h
                    break;
                }
            }
            outputs[s] = h;
        }
        return {outputs[0].stack(std::span<const G>(outputs).subspan(1), 0), h, cell == rnn_cell::lstm ? c : G::zeros(shape_t{0})};
    }
}
#endif
