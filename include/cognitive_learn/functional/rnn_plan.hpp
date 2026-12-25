#pragma once

#include <cognitive_learn/module.hpp>

/**
 * @file rnn_plan.hpp
 * @brief Cell type and sizes of one recurrent layer running in one direction.
 */

#include <cstddef>

namespace cognitive {
    /// The recurrent cell: Elman with tanh or relu, LSTM, or GRU.
    enum class rnn_cell { tanh, relu, lstm, gru };

    namespace detail {
        /**
         * Arrays are packed row-major: x {steps, batch, input}, weight_ih {gates * hidden, input},
         * weight_hh {gates * hidden, hidden}, bias {bias_parts * hidden}, states {batch, hidden} and the
         * output of a layer {steps, batch, hidden}.
         *
         * Gate order: LSTM i, f, g, o; GRU r, z, n. The GRU bias has four parts: r, z, n (added to the input
         * term) and hn (added to the hidden term, which the reset gate multiplies).
         */
        struct rnn_plan {
            rnn_cell cell = rnn_cell::tanh;
            std::size_t steps = 0, batch = 0, input = 0, hidden = 0;
            bool reverse = false;   ///< read the sequence from the last step to the first

            std::size_t gates() const noexcept { return cell == rnn_cell::lstm ? 4 : cell == rnn_cell::gru ? 3 : 1; }
            std::size_t bias_parts() const noexcept { return cell == rnn_cell::lstm || cell == rnn_cell::gru ? 4 : 1; }
            bool has_cell_state() const noexcept { return cell == rnn_cell::lstm; }
            /// Multiply-adds of the matrix products of the forward pass.
            std::size_t work() const noexcept { return steps * batch * gates() * hidden * (input + hidden); }
        };
    }
}
