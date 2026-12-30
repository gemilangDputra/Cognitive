#pragma once

/**
 * @file functional/functional.hpp
 * @brief The functional form of cognitive_learn: plain functions, no layer object and no state.
 *
 *     namespace F = cognitive::learn::functional;
 *     auto h = F::relu(F::batch_norm(x, mean, var, gamma, beta, true));
 *     auto e = F::embedding(ids, table);
 *     auto d = F::dropout(h, 0.2, training);
 *     auto n = F::layer_norm(h, {16});
 *     auto c = F::conv2d(x, kernel, bias, 1, 1);
 *     auto s = F::lstm(x, weights);
 *     auto u = F::unfold(x, 3);
 *
 * A function takes everything it needs as arguments, parameters and running statistics included, and the
 * caller owns them. The layers in `nn::` (`nn::embedding`, `nn::dropout`, `nn::layer_norm`, `nn::batch_norm`,
 * `nn::flatten`, `nn::conv1d`, `nn::conv2d`, `nn::conv3d`, `nn::rnn`, `nn::lstm`, `nn::gru`, the transformer
 * layers) are the stateful form: they derive from `nn::module`, own their parameters, and call these
 * functions. Use the functions for a one-off computation or your own layer, the layers inside `nn::sequential`.
 *
 * The activations are repeated here (`functional::relu` is `activation::relu`) so one namespace has them all.
 * Each header also compiles on its own.
 */

#include <cognitive_learn/activation/activation.hpp>
#include <cognitive_learn/functional/attention.hpp>
#include <cognitive_learn/functional/pool.hpp>
#include <cognitive_learn/functional/positional.hpp>
#include <cognitive_learn/functional/transposed_conv.hpp>
#include <cognitive_learn/functional/batch_norm.hpp>
#include <cognitive_learn/functional/conv.hpp>
#include <cognitive_learn/functional/dropout.hpp>
#include <cognitive_learn/functional/embedding.hpp>
#include <cognitive_learn/functional/flatten.hpp>
#include <cognitive_learn/functional/layer_norm.hpp>
#include <cognitive_learn/functional/rnn.hpp>
#include <cognitive_learn/functional/transformer.hpp>
#include <cognitive_learn/functional/unfold.hpp>

namespace cognitive::learn::functional {
    using activation::gelu;
    using activation::relu;
    using activation::sigmoid;
    using activation::softmax;
    using activation::softplus;
    using activation::tanh;
}
