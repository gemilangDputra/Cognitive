#pragma once

/**
 * @file optimizer/rmsprop.hpp
 * @brief RMSprop: per-element step sizes from a moving average of squared gradients.
 *
 *     cognitive::learn::optimizer::rmsprop_config<float> cfg{0.001f, 0.99f, 1e-8f};
 *     cognitive::learn::optimizer::rmsprop<float> opt(cfg);
 *     opt.add_param(w);
 *     // per batch: forward, backward, then
 *     opt.step();
 *     opt.zero_grad();
 *
 * Per element, with g the gradient and s the running average of g^2:
 *     s <- alpha * s + (1 - alpha) * g^2
 *     p <- p - lr * g / (sqrt(s) + eps)
 *
 * With `weight_decay != 0`, `g <- g + weight_decay * p` first (L2 penalty, applied after gradient clipping).
 *
 * `opt.save("rmsprop")` and `opt.load("rmsprop")` keep the hyperparameters and `square_avg` of every parameter in `rmsprop.copt`.
 */

#include <cstddef>
#include <string_view>
#include <vector>

#include <cognitive/tensor/tensor.hpp>
#include <cognitive_learn/optimizer/optimizer_base.hpp>

namespace cognitive::learn::optimizer {
    /**
     * @brief Hyperparameters of `rmsprop`.
     * @tparam T element type of the parameters.
     */
    template<typename T>
    struct rmsprop_config {
        /// Step size `lr`.
        T learning_rate = T{0.01};
        /// Decay `alpha` of the squared-gradient average, in `[0, 1)`.
        T alpha = T{0.99};
        /// Small constant added to `sqrt(s)` so the division never hits zero.
        T eps = T{1e-8};
        /// L2 penalty added to the gradient. Zero disables it.
        T weight_decay = T{0};
    };

    /**
     * @brief RMSprop optimizer over a set of parameter tensors.
     * @tparam T element type of the parameters.
     * @tparam D device of the parameters, `device::kind::opencl` for OpenCL tensors.
     */
    template<typename T, device::kind D = device::kind::cpu>
    class rmsprop : public optimizer_base<rmsprop<T, D>, T, rmsprop_config<T>, D> {
        using base = optimizer_base<rmsprop<T, D>, T, rmsprop_config<T>, D>;

        public:
        /// @param config hyperparameters, copied and checked.
        explicit rmsprop(const rmsprop_config<T>& config) : base(config) { check(config); }

        /// Name of this optimizer in a `.copt` file.
        static constexpr std::string_view kind = "rmsprop";

        /// Calls `f(name, value)` for every hyperparameter. Used by `save` and `load`.
        template<class F>
        static void visit_config(rmsprop_config<T>& config, F&& f) {
            f("learning_rate", config.learning_rate);
            f("alpha", config.alpha);
            f("eps", config.eps);
            f("weight_decay", config.weight_decay);
        }

        /// Hyperparameters that older `.copt` files do not have.
        static bool optional_hyperparameter(std::string_view name) {
            return name == "weight_decay";
        }

        /// The state tensors of parameter `k`: its squared-gradient average `square_avg`. Used by `save`.
        std::vector<state_slot<T, D>> export_state(std::size_t k) const {
            std::vector<state_slot<T, D>> slots;
            slots.push_back(state_slot<T, D>{"square_avg", square_avg_[k]});
            return slots;
        }

        /// Checks `slots` against the parameters, then replaces the state. Used by `load`.
        void import_state(const rmsprop_config<T>& config, std::vector<std::vector<state_slot<T, D>>>& slots, std::string_view source) {
            check(config);
            for (std::size_t k = 0; k < this->params_.size(); ++k) {
                base::expect_slots(slots[k], {"square_avg"}, k, source);
                base::expect_shape(base::slot(slots[k], "square_avg"), this->params_[k]->shape(), "square_avg", k, source);
            }
            for (std::size_t k = 0; k < this->params_.size(); ++k) square_avg_[k] = base::slot(slots[k], "square_avg");
        }

        /**
         * @brief Registers a parameter and allocates its zero squared-gradient average.
         * @param param parameter tensor, usually one with `requires_grad`.
         */
        void add_param(tensor<T, D>& param) {
            base::add_param(param);
            square_avg_.push_back(tensor<T, D>::zeros(param.shape()));
        }

        /**
         * @brief One update of every registered parameter that has a gradient.
         *
         * Updates are written in place, with autograd switched off for the duration.
         */
        void step() {
            typename base::no_grad_guard guard;

            if (!this->prepare_clip()) return;

            const T lr = this->config_.learning_rate;
            const T wd = this->config_.weight_decay;
            const T alpha = this->config_.alpha;
            const T eps = this->config_.eps;

            for (std::size_t k = 0; k < this->params_.size(); ++k) {
                tensor<T, D>& p = *this->params_[k];
                if (!p.grad()) continue;
                tensor<T, D> g = this->clipped(*p.grad());
                if (wd != T{0}) g = g + p * wd;
                tensor<T, D>& s = square_avg_[k];

                // s = alpha * s + (1 - alpha) * g^2
                s *= alpha;
                s += (g * g) * (T{1} - alpha);

                // p = p - lr * g / (sqrt(s) + eps)
                tensor<T, D> denom = s.sqrt();
                denom += eps;
                p -= (g / denom) * lr;
            }
        }

        private:
        static void check(const rmsprop_config<T>& c) {
            if (!(c.weight_decay >= T{0}) || !std::isfinite(c.weight_decay)) {
                log::raise<log::code::weight_decay_invalid>("rmsprop", c.weight_decay);
            }
        }

        /// Moving average of g^2 per parameter, same index as `params_`.
        std::vector<tensor<T, D>> square_avg_;
    };
}