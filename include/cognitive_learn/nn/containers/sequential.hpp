#pragma once

/**
 * @file nn/containers/sequential.hpp
 * @brief Runs layers one after another: the output of each becomes the input of the next.
 *
 *     nn::sequential model{
 *         nn::linear<float>(784, 30),
 *         nn::relu<float>{},               // no arguments: write {} (see note below)
 *         nn::linear<float>(30, 10)};
 *
 *     auto y = model(x);                    // forward through every layer
 *     for (auto* p : model.parameters()) opt.add_param(*p);
 *     model.num_parameters();               // 784*30 + 30 + 30*10 + 10
 *
 * The element type `T` is part of the type: `sequential<float, Layers...>`. Every layer must use
 * the same `T`, which is checked at compile time. The deduction guide takes `T` from the first layer,
 * so `nn::sequential model{...}` works without naming it.
 *
 * Layers without constructor arguments are written with `{}`. With `()`, the declaration
 * `sequential model(relu<float>(), ...)` is read as a function declaration (vexing parse).
 *
 * `model.train()` / `model.eval()` switch every layer that has a training and an evaluation mode
 * (`nn::dropout`, `nn::batch_norm`); see nn/module.hpp.
 *
 * The container stores its layers by value. `parameters()` returns pointers into it,
 * so do not move or copy the sequential after registering its parameters with an optimizer.
 */

#include <cognitive_learn/nn/module.hpp>

#include <concepts>
#include <cstddef>
#include <tuple>
#include <utility>
#include <vector>

namespace cognitive::learn::nn {
    /**
     * @brief Chains layers in the order given.
     * @tparam T       element type of every tensor in the chain.
     * @tparam Layers  layer types, each with `value_type == T` and satisfying `layer_like<L, T>`.
     */
    template<class T, class... Layers>
    class sequential : public module<sequential<T, Layers...>, T> {
        static_assert(sizeof...(Layers) > 0, "sequential needs at least one layer");
        static_assert((std::same_as<typename Layers::value_type, T> && ...),
                      "every layer in sequential<T, ...> must use the same element type T");
        static_assert((layer_like<Layers, T> && ...),
                      "every layer must provide forward(const tensor<T>&) and collect_parameters(out)");

        public:
        /// Element type of the chain.
        using value_type = T;

        /// Takes the layers by value, in order.
        explicit sequential(Layers... layers) : layers_(std::move(layers)...) {}

        /// Runs `x` through every layer in order.
        tensor<T> forward(const tensor<T>& x) {
            return std::apply([&](auto&... layer) {
                tensor<T> y = x;
                ((y = layer(y)), ...);
                return y;
            }, layers_);
        }

        /// Appends the trainable tensors of every layer, in layer order.
        void collect_parameters(std::vector<tensor<T>*>& out) {
            std::apply([&](auto&... layer) { (layer.collect_parameters(out), ...); }, layers_);
        }

        /// Training or evaluation mode for the chain: passed on to every layer that has modes.
        void train(bool mode = true) {
            module<sequential<T, Layers...>, T>::train(mode);
            std::apply([&](auto&... layer) { (set_training(layer, mode), ...); }, layers_);
        }

        /// Layer at position `I` (0 is the first one applied).
        template<std::size_t I>
        auto& layer() { return std::get<I>(layers_); }

        /// Layer at position `I`, read-only.
        template<std::size_t I>
        const auto& layer() const { return std::get<I>(layers_); }

        /// Number of layers in the chain.
        static constexpr std::size_t size() noexcept { return sizeof...(Layers); }

        /// Total count of trainable scalars over all layers.
        std::size_t num_parameters() {
            std::size_t n = 0;
            for (const tensor<T>* p : this->parameters()) n += p->size();
            return n;
        }

        private:
        std::tuple<Layers...> layers_;
    };

    /// `sequential{layers...}` takes its element type from the first layer.
    template<class... Layers>
    sequential(Layers...) -> sequential<typename std::tuple_element_t<0, std::tuple<Layers...>>::value_type, Layers...>;
    }