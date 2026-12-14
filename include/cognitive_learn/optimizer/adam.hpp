#pragma once

/**
 * @file optimizer/adam.hpp
 * @brief Adam, and AdamW through `weight_decay`.
 *
 *     adam_config<float> cfg{0.001f, 0.9f, 0.999f, 1e-8f, 0.0f};   // plain Adam
 *     adam_config<float> cfg{0.001f, 0.9f, 0.999f, 1e-8f, 0.01f};  // AdamW
 *     adam<float> opt(cfg);
 *     opt.add_param(w);
 *     opt.step();
 *     opt.zero_grad();
 *
 * Per element, with g the gradient and t the number of steps taken by that parameter:
 *     p <- p * (1 - lr * weight_decay)                  decoupled decay, only when weight_decay != 0
 *     m <- b1 * m + (1 - b1) * g
 *     v <- b2 * v + (1 - b2) * g^2
 *     mhat = m / (1 - b1^t),   vhat = v / (1 - b2^t)
 *     p <- p - lr * mhat / (sqrt(vhat) + eps)
 *
 * The decay is applied to `p` directly, not through `g`, so it is not rescaled by `v`. That is what
 * makes it AdamW rather than Adam with an L2 term. b1^t and b2^t are running products, so no `pow`.
 */

#include <cstddef>
#include <vector>

#include <cognitive/tensor/tensor.hpp>
#include <cognitive_learn/optimizer/optimizer_base.hpp>

namespace cognitive::learn::optimizer {
    /**
     * @brief Hyperparameters of `adam`.
     * @tparam T element type of the parameters.
     */
    template<typename T>
    struct adam_config {
        /// Step size `lr`.
        T learning_rate = T{0.001};
        /// Decay `b1` of the gradient average, in `[0, 1)`.
        T beta1 = T{0.9};
        /// Decay `b2` of the squared-gradient average, in `[0, 1)`.
        T beta2 = T{0.999};
        /// Small constant added to `sqrt(vhat)` so the division never hits zero.
        T eps = T{1e-8};
        /// Decoupled weight decay. Zero gives plain Adam; a nonzero value gives AdamW.
        T weight_decay = T{0};
    };

    /**
     * @brief Adam optimizer over a set of parameter tensors.
     * @tparam T element type of the parameters.
     */
    template<typename T>
    class adam : public optimizer_base<adam<T>, T, adam_config<T>> {
        using base = optimizer_base<adam<T>, T, adam_config<T>>;

        public:
        using base::base;

        /**
         * @brief Registers a parameter and allocates its zero state.
         * @param param parameter tensor, usually one with `requires_grad`.
         */
        void add_param(tensor<T>& param) {
            base::add_param(param);
            state_.emplace_back(param.shape());
        }

        /**
         * @brief One update of every registered parameter that has a gradient.
         *
         * Updates are written in place, with autograd switched off for the duration.
         */
        void step() {
            typename base::no_grad_guard guard;

            const T lr = this->config_.learning_rate;
            const T b1 = this->config_.beta1;
            const T b2 = this->config_.beta2;
            const T eps = this->config_.eps;
            const T wd = this->config_.weight_decay;

            for (std::size_t k = 0; k < this->params_.size(); ++k) {
                tensor<T>& p = *this->params_[k];
                if (!p.grad()) continue;
                const tensor<T> g = *p.grad();
                state& s = state_[k];

                // AdamW: decay before the step, so it uses the old p
                if (wd != T{0}) p *= (T{1} - lr * wd);

                // m = b1 * m + (1 - b1) * g
                s.m *= b1;
                s.m += g * (T{1} - b1);

                // v = b2 * v + (1 - b2) * g^2
                s.v *= b2;
                s.v += (g * g) * (T{1} - b2);

                // b^t as running products
                s.b1_pow *= b1;
                s.b2_pow *= b2;

                // mhat = m / (1 - b1^t), vhat = v / (1 - b2^t)
                tensor<T> mhat = s.m * (T{1} / (T{1} - s.b1_pow));
                tensor<T> denom = (s.v * (T{1} / (T{1} - s.b2_pow))).sqrt();
                denom += eps;

                // p = p - lr * mhat / (sqrt(vhat) + eps)
                mhat /= denom;
                p -= mhat * lr;
            }
        }

        private:
        /// Adam state of one parameter.
        struct state {
            /// Gradient average.
            tensor<T> m;
            /// Squared-gradient average.
            tensor<T> v;
            /// beta1^t, running product.
            T b1_pow = T{1};
            /// beta2^t, running product.
            T b2_pow = T{1};

            explicit state(const shape_t& shape)
                : m(tensor<T>::zeros(shape)), v(tensor<T>::zeros(shape)) {}
        };

        /// Adam state per parameter, same index as `params_`.
        std::vector<state> state_;
    };
}