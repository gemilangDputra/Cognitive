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
 * Training and evaluation: a layer that behaves differently in the two (`nn::dropout`, `nn::batch_norm`) reads
 * `training()`. A module starts in training mode. `layer.train()` / `layer.train(false)` / `layer.eval()` change
 * it, and `nn::sequential` passes the change on to every layer in it. The `trainer` switches its model itself:
 * training mode in `fit` / `update`, evaluation mode in `predict` / `evaluate` (and back afterwards).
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

        /// Training mode (the default) or evaluation mode, for layers that behave differently in the two.
        void train(bool mode = true) noexcept { training_ = mode; }

        /// Evaluation mode: `train(false)`. Goes through the derived class, so a container passes it on.
        void eval() { self().train(false); }

        /// True in training mode.
        bool training() const noexcept { return training_; }

        protected:
        Derived& self() { return static_cast<Derived&>(*this); }

        private:
        bool training_ = true;
    };

    /// Puts `m` in training or evaluation mode when it has `train(bool)`; a layer without it is left alone.
    template<class M>
    void set_training(M& m, bool mode) {
        if constexpr (requires { m.train(mode); }) m.train(mode);
    }

    /// Sets the mode of `m` for a scope and puts the previous one back (nothing happens for a type without modes).
    template<class M>
    class training_scope {
        public:
        training_scope(M& m, bool mode) : m_(m) {
            if constexpr (requires { m.training(); }) previous_ = m.training();
            set_training(m_, mode);
        }
        training_scope(const training_scope&) = delete;
        training_scope& operator=(const training_scope&) = delete;
        ~training_scope() { set_training(m_, previous_); }

        private:
        M& m_;
        bool previous_ = true;
    };
}
