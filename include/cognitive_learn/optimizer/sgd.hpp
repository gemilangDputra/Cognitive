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
 * `opt.save("sgd")` and `opt.load("sgd")` keep `learning_rate`, `momentum` and the velocities in `sgd.copt`.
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
    };

    /**
     * @brief Stochastic gradient descent over a set of parameter tensors.
     * @tparam T element type of the parameters.
     */
    template<typename T>
    class sgd : public optimizer_base<sgd<T>, T, sgd_config<T>> {
        using base = optimizer_base<sgd<T>, T, sgd_config<T>>;

        public:
        using base::base;

        /// Name of this optimizer in a `.copt` file.
        static constexpr std::string_view kind = "sgd";

        /// Calls `f(name, value)` for every hyperparameter. Used by `save` and `load`.
        template<class F>
        static void visit_config(sgd_config<T>& config, F&& f) {
            f("learning_rate", config.learning_rate);
            f("momentum", config.momentum);
        }

        /// The state tensors of parameter `k`: its velocity, when the momentum is not zero. Used by `save`.
        std::vector<state_slot<T>> export_state(std::size_t k) const {
            std::vector<state_slot<T>> slots;
            if (velocity_[k]) slots.push_back(state_slot<T>{"velocity", *velocity_[k]});
            return slots;
        }

        /// Checks `slots` against the parameters and `config`, then replaces the velocities. Used by `load`.
        void import_state(const sgd_config<T>& config, std::vector<std::vector<state_slot<T>>>& slots, std::string_view source) {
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
        void add_param(tensor<T>& param) {
            base::add_param(param);
            if (this->config_.momentum != T{0}) {
                velocity_.emplace_back(tensor<T>::zeros(param.shape()));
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

            const T lr = this->config_.learning_rate;
            const T mu = this->config_.momentum;

            for (std::size_t k = 0; k < this->params_.size(); ++k) {
                tensor<T>& p = *this->params_[k];
                if (!p.grad()) continue;
                const tensor<T> g = *p.grad();

                if (mu == T{0}) {
                    // p = p - lr * g
                    p -= g * lr;
                } else {
                    // v = mu * v + g;  p = p - lr * v
                    tensor<T>& v = *velocity_[k];
                    v *= mu;
                    v += g;
                    p -= v * lr;
                }
            }
        }

        private:
        /// One velocity per parameter, same index as `params_`. Empty when momentum is 0.
        std::vector<std::optional<tensor<T>>> velocity_;
    };
}