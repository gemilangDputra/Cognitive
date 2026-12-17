#pragma once

/**
 * @file nn/module.hpp
 * @brief Base of every neural-network layer.
 *
 * A layer derives from `module<Derived, T>` (CRTP) and provides:
 *   - `tensor<T> forward(const tensor<T>& x)`                    the computation (public)
 *   - `void collect_parameters(std::vector<tensor<T>*>& out)`    its trainable tensors (public)
 *
 * Backward needs no code: autograd records the operations done in `forward`.
 *
 *     template<class T>
 *     class scale : public nn::module<scale<T>, T> {
 *         public:
 *         tensor<T> forward(const tensor<T>& x) { return x * k_; }
 *         void collect_parameters(std::vector<tensor<T>*>& out) { out.push_back(&k_); }
 *         private:
 *         tensor<T> k_ = ...;
 *     };
 */

#include <cognitive_learn/module.hpp>
#include <cognitive/tensor/tensor.hpp>

#include <concepts>
#include <vector>

namespace cognitive::learn::nn {
    /// A type usable as a layer of element type `T`: has `forward` and `collect_parameters`.
    template<class L, class T>
    concept layer_like = requires(L& l, const tensor<T>& x, std::vector<tensor<T>*>& out) {
        { l.forward(x) } -> std::same_as<tensor<T>>;
        l.collect_parameters(out);
    };

    /**
     * @brief Common interface of layers: `operator()` runs `forward`, `parameters()` lists the trainables.
     * @tparam Derived the layer class itself (CRTP).
     * @tparam T       element type of the tensors.
     */
    template<class Derived, class T>
    class module {
        public:
        /// Element type of the layer's tensors.
        using value_type = T;

        /// Runs the layer: `y = layer(x)`.
        tensor<T> operator()(const tensor<T>& x) {
            static_assert(layer_like<Derived, T>, "layer must provide forward(x) and collect_parameters(out)");
            return self().forward(x);
        }

        /// Pointers to every trainable tensor, in registration order.
        std::vector<tensor<T>*> parameters() {
            std::vector<tensor<T>*> out;
            self().collect_parameters(out);
            return out;
        }

        protected:
        Derived& self() { return static_cast<Derived&>(*this); }
    };
}
