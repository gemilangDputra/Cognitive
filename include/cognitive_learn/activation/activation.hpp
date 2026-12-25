#pragma once

/**
 * @file activation.hpp
 * @brief The neural-network activations of cognitive_learn, all in one include.
 *
 *     cognitive::learn::activation::relu(x)        max(x, 0)
 *     cognitive::learn::activation::gelu(x)        x * Phi(x), the exact (erf) form
 *     cognitive::learn::activation::sigmoid(x)    1 / (1 + exp(-x))
 *     cognitive::learn::activation::tanh(x)       tanh(x)
 *     cognitive::learn::activation::softmax(x, 1)  along dimension 1 (default -1, the last)
 *
 * Each one lives in its own header and compiles on its own: include just the one you need
 * (`<cognitive_learn/activation/softmax.hpp>`) or this file for all of them.
 *
 */

#include <cognitive_learn/activation/gelu.hpp>
#include <cognitive_learn/activation/relu.hpp>
#include <cognitive_learn/activation/softmax.hpp>
#include <cognitive_learn/activation/tanh.hpp>
#include <cognitive_learn/activation/sigmoid.hpp>