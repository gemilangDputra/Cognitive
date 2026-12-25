#pragma once

/**
 * @file nn/concepts.hpp
 * @brief Public concepts for the parts of a training loop: model, loss and optimizer.
 *
 * `trainer` checks its arguments with these, and your own code can use them the same way, for example
 * to constrain a training loop of your own:
 *
 *     template<nn::trainable_model<float> Model, nn::loss_function<float> Loss, nn::optimizer_like<float> Opt>
 *     void train_step(Model& model, const Loss& loss, Opt& opt, const tensor<float>& x, const tensor<float>& y);
 *
 *     static_assert(nn::loss_function<my_loss, float>);
 *
 * All three check by behaviour (duck typing with exact signatures), not by inheritance.
 */

#include <concepts>
#include <vector>

#include <cognitive/tensor/core.hpp>
#include <cognitive_learn/nn/module.hpp>    // layer_like

namespace cognitive::learn::nn {
    /// Model: a layer that also lists its trainable tensors, with `parameters()` returning exactly that type.
    template<class M, class T>
    concept trainable_model = layer_like<M, T> && requires(M& m) {
        { m.parameters() } -> std::same_as<std::vector<tensor<T>*>>;
    };

    /// Loss: callable with (prediction, target), returning a tensor of the same element type.
    template<class F, class T>
    concept loss_function = requires(const F& f, const tensor<T>& prediction, const tensor<T>& target) {
        { f(prediction, target) } -> std::same_as<tensor<T>>;
    };

    /// Optimizer: registers parameters, takes a step, and clears gradients.
    template<class O, class T>
    concept optimizer_like = requires(O& o, tensor<T>& param) {
        { o.add_param(param) } -> std::same_as<void>;
        { o.step() } -> std::same_as<void>;
        { o.zero_grad() } -> std::same_as<void>;
    };
}
