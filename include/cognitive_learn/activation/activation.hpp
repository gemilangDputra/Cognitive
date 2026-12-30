#pragma once

/**
 * @file activation.hpp
 * @brief The neural-network activations of cognitive_learn, all in one include.
 *
 *     cognitive::learn::activation::relu(x)        max(x, 0)
 *     cognitive::learn::activation::gelu(x)        x * Phi(x), the exact (erf) form
 *     cognitive::learn::activation::sigmoid(x)    1 / (1 + exp(-x))
 *     cognitive::learn::activation::softplus(x)   log(1 + exp(x))
 *     cognitive::learn::activation::tanh(x)       tanh(x)
 *     cognitive::learn::activation::softmax(x, 1)  along dimension 1 (default -1, the last)
 *
 * Each one lives in its own header and compiles on its own: include just the one you need
 * (`<cognitive_learn/activation/softmax.hpp>`) or this file for all of them.
 *
 * Which kernel runs:
 *   OpenCL tensor   a kernel of its own (kernel/opencl/program/activation.cl) where it saves passes,
 *                   else the existing tensor operation.
 *   CPU tensor      `automatic` takes oneDNN, then Eigen, for large packed tensors when they can run the
 *                   operation, else the generic loop. A backend named in `<...>` is strict: it runs or reports an error.
 */

#include <cognitive_learn/activation/gelu.hpp>
#include <cognitive_learn/activation/relu.hpp>
#include <cognitive_learn/activation/softmax.hpp>
#include <cognitive_learn/activation/softplus.hpp>
#include <cognitive_learn/activation/tanh.hpp>
#include <cognitive_learn/activation/sigmoid.hpp>