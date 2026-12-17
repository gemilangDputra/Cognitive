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
 */

#include <cstddef>
#include <optional>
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