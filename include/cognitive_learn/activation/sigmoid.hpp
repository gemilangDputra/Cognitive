#pragma once

/**
 * @file activation/sigmoid.hpp
 * @brief Logistic sigmoid under the activation name: `sigmoid(x) = 1 / (1 + exp(-x))`.
 *
 *     cognitive::learn::activation::sigmoid(x)
 *
 * Only a forwarder: the implementation, the backends (oneDNN eltwise logistic, Eigen) and the
 * gradient live in the core (`cognitive::sigmoid`, ops/unary_extra.hpp). This name exists so that
 * the activations can be read from one namespace in a network definition.
 */

#include <cognitive/backend/selection.hpp>    // selector, automatic
#include <cognitive/ops/unary_extra.hpp>      // cognitive::sigmoid
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/tensor/core.hpp>
#include <cognitive_learn/module.hpp>

namespace cognitive::learn::activation {
    /// Logistic sigmoid. Forwards to `cognitive::sigmoid<B>` with the same backend choice.
    template<backend::selector B = backend::automatic, typename T> requires properties::can_float_math<T>
    tensor<T> sigmoid(const tensor<T>& a) {
        return cognitive::sigmoid<B>(a);
    }
}
