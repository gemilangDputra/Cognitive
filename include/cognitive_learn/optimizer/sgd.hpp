#pragma once

/**
 * @file optimizer/sgd.hpp
 * @brief Stochastic gradient descent with optional momentum.
 *
 *     cognitive::learn::optimizer::sgd_config<float> cfg{0.1f, 0.9f};
 *     cognitive::learn::optimizer::sgd<float> opt(cfg);
 *     opt.add_param(w);
 *     opt.add_param(b);
 *     // per batch: forward, backward, then
 *     opt.step();
 *     opt.zero_grad();
 *
 * With `momentum == 0`: `p <- p - lr * g`.
 * With `momentum != 0`: `v <- mu * v + g`, `p <- p - lr * v`, one velocity tensor per parameter.
 *
 * With `nesterov`: the step uses `g + mu * v` (after `v` is updated) instead of `v`; needs `momentum > 0`.
 * With `weight_decay != 0`: `g <- g + weight_decay * p` first (L2 penalty, applied after gradient clipping).
 *
 * `opt.save("sgd")` and `opt.load("sgd")` keep the hyperparameters and the velocities in `sgd.copt`.
 */

#include <cstddef>
#include <optional>
#include <string_view>
#include <vector>

#include <cognitive/tensor/tensor.hpp>
#include <cognitive_learn/optimizer/optimizer_base.hpp>

namespace cognitive::learn::optimizer {
    /**
     * @brief Hyperparameters of `sgd`.
     * @tparam T element type of the parameters.
     */
    template<typename T>
    struct sgd_config {
        /// Step size `lr` applied to each update.
        T learning_rate = T{0.01};
        /// Momentum factor `mu`. Zero disables the velocity buffers.
        T momentum = T{0};
        /// L2 penalty added to the gradient. Zero disables it.
        T weight_decay = T{0};
        /// Nesterov momentum. Needs `momentum > 0`.
        bool nesterov = false;
    };

    /**
     * @brief Stochastic gradient descent over a set of parameter tensors.
     * @tparam T element type of the parameters.
     * @tparam D device of the parameters, `device::kind::opencl` for OpenCL tensors.
     */
    template<typename T, device::kind D = device::kind::cpu>
    class sgd : public optimizer_base<sgd<T, D>, T, sgd_config<T>, D> {
        using base = optimizer_base<sgd<T, D>, T, sgd_config<T>, D>;

        public:
        /// @param config hyperparameters, copied and checked.
        explicit sgd(const sgd_config<T>& config) : base(config) { check(config); }

        /// Name of this optimizer in a `.copt` file.
        static constexpr std::string_view kind = "sgd";

        /// Calls `f(name, value)` for every hyperparameter. Used by `save` and `load`.
        template<class F>
        static void visit_config(sgd_config<T>& config, F&& f) {
            f("learning_rate", config.learning_rate);
            f("momentum", config.momentum);
            f("weight_decay", config.weight_decay);
            T nesterov = config.nesterov ? T{1} : T{0};
            f("nesterov", nesterov);
            config.nesterov = nesterov != T{0};
        }

        /// Hyperparameters that older `.copt` files do not have.
        static bool optional_hyperparameter(std::string_view name) {
            return name == "weight_decay" || name == "nesterov";
        }

        /// The state tensors of parameter `k`: its velocity, when the momentum is not zero. Used by `save`.
        std::vector<state_slot<T, D>> export_state(std::size_t k) const {
            std::vector<state_slot<T, D>> slots;
            if (velocity_[k]) slots.push_back(state_slot<T, D>{"velocity", *velocity_[k]});
            return slots;
        }

        /// Checks `slots` against the parameters and `config`, then replaces the velocities. Used by `load`.
        void import_state(const sgd_config<T>& config, std::vector<std::vector<state_slot<T, D>>>& slots, std::string_view source) {
            check(config);
            const bool has_velocity = config.momentum != T{0};
            for (std::size_t k = 0; k < this->params_.size(); ++k) {
                if (has_velocity) {
                    base::expect_slots(slots[k], {"velocity"}, k, source);
                    base::expect_shape(base::slot(slots[k], "velocity"), this->params_[k]->shape(), "velocity", k, source);
                } else {
                    base::expect_slots(slots[k], {}, k, source);
                }
            }
            for (std::size_t k = 0; k < this->params_.size(); ++k) {
                if (has_velocity) {
                    velocity_[k] = base::slot(slots[k], "velocity");
                } else {
                    velocity_[k] = std::nullopt;
                }
            }
        }

        /**
         * @brief Registers a parameter. With nonzero momentum, also allocates its zero velocity.
         * @param param parameter tensor, usually one with `requires_grad`.
         */
        void add_param(tensor<T, D>& param) {
            base::add_param(param);
            if (this->config_.momentum != T{0}) {
                velocity_.emplace_back(tensor<T, D>::zeros(param.shape()));
            } else {
                velocity_.emplace_back(std::nullopt);
            }
        }

        /**
         * @brief One update of every registered parameter that has a gradient.
         *
         * Updates are written in place. Autograd is switched off for the duration, so the
         * update itself is not recorded and does not warn about in-place ops on leaves.
         */
        void step() {
            typename base::no_grad_guard guard;

            if (!this->prepare_clip()) return;

            const T lr = this->config_.learning_rate;
            const T mu = this->config_.momentum;
            const T wd = this->config_.weight_decay;
            const bool nesterov = this->config_.nesterov;

            for (std::size_t k = 0; k < this->params_.size(); ++k) {
                tensor<T, D>& p = *this->params_[k];
                if (!p.grad()) continue;
                tensor<T, D> g = this->clipped(*p.grad());
                if (wd != T{0}) g = g + p * wd;

                if (mu == T{0}) {
                    // p = p - lr * g
                    p -= g * lr;
                } else {
                    // v = mu * v + g;  p = p - lr * v
                    tensor<T, D>& v = *velocity_[k];
                    v *= mu;
                    v += g;
                    if (nesterov) {
                        p -= (g + v * mu) * lr;
                    } else {
                        p -= v * lr;
                    }
                }
            }
        }

        private:
        static void check(const sgd_config<T>& c) {
            if (!(c.weight_decay >= T{0}) || !std::isfinite(c.weight_decay)) {
                log::raise<log::code::weight_decay_invalid>("sgd", c.weight_decay);
            }
            if (c.nesterov && !(c.momentum > T{0})) log::raise<log::code::nesterov_needs_momentum>("sgd", c.momentum);
        }

        /// One velocity per parameter, same index as `params_`. Empty when momentum is 0.
        std::vector<std::optional<tensor<T, D>>> velocity_;
    };
}