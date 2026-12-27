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
 * Device: every layer takes `device::kind` as its last template argument (CPU by default), for example
 * `nn::linear<float, device::kind::opencl>`. Containers and the `trainer` take the device from their layers.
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
#include <cognitive/tensor/tensor_opencl.hpp>   // empty without OpenCL

#include <concepts>
#include <cstddef>
#include <vector>

namespace cognitive::learn::nn {
    /// Device a layer or model works on: its `device_kind`, CPU for a type that does not say.
    template<class L>
    inline constexpr device::kind device_of_v = [] {
        if constexpr (requires { L::device_kind; }) return L::device_kind;
        else return device::kind::cpu;
    }();

    /// A type usable as a layer of element type `T` on device `D`: has `forward` and `collect_parameters`.
    template<class L, class T, device::kind D = device::kind::cpu>
    concept layer_like = requires(L& l, const tensor<T, D>& x, std::vector<tensor<T, D>*>& out) {
        { l.forward(x) } -> std::same_as<tensor<T, D>>;
        l.collect_parameters(out);
    };

    /**
     * @brief Common interface of layers: `operator()` runs `forward`, `parameters()` lists the trainables.
     * @tparam Derived the layer class itself (CRTP).
     * @tparam T       element type of the tensors.
     * @tparam D       device of the tensors, CPU by default.
     */
    template<class Derived, class T, device::kind D = device::kind::cpu>
    class module {
        public:
        /// Element type of the layer's tensors.
        using value_type = T;
        /// The tensor this layer takes, returns and trains.
        using tensor_type = tensor<T, D>;
        /// Device of the parameters and of the computation.
        static constexpr device::kind device_kind = D;

        /// Runs the layer: `y = layer(x)`.
        tensor_type operator()(const tensor_type& x) {
            static_assert(layer_like<Derived, T, D>, "layer must provide forward(x) and collect_parameters(out)");
            return self().forward(x);
        }

        /// Pointers to every trainable tensor, in registration order.
        std::vector<tensor_type*> parameters() {
            std::vector<tensor_type*> out;
            self().collect_parameters(out);
            return out;
        }

        /// Total count of trainable scalars.
        std::size_t num_parameters() {
            std::size_t n = 0;
            for (const tensor_type* p : parameters()) n += p->size();
            return n;
        }

        /// Training mode (the default) or evaluation mode, for layers that behave differently in the two.
        void train(bool mode = true) noexcept { training_ = mode; }

        /// Evaluation mode: `train(false)`. Goes through the derived class, so a container passes it on.
        void eval() { self().train(false); }

        /// True in training mode.
        bool training() const noexcept { return training_; }

        protected:
        Derived& self() { return static_cast<Derived&>(*this); }

        /// A tensor the layer keeps on its device. Initial values are made on the host, so a seed gives the
        /// same weights on every device.
        static tensor_type buffer(const tensor<T>& host) {
            if constexpr (D == device::kind::cpu) return host;
            else return host.template to<D>();
        }

        /// The same, as a trainable parameter.
        static tensor_type parameter(const tensor<T>& host) {
            tensor_type p = buffer(host);
            p.set_requires_grad(true);
            return p;
        }

        private:
        bool training_ = true;
    };

    /// Base of the layers without trainable tensors.
    template<class Derived, class T, device::kind D>
    class stateless_module : public module<Derived, T, D> {
        public:
        void collect_parameters(std::vector<tensor<T, D>*>&) {}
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
