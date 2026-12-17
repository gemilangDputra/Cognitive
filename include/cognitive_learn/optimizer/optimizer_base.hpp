#pragma once

/**
 * @file optimizer/optimizer_base.hpp
 * @brief Shared part of every optimizer: parameter registry, config and zero_grad.
 *
 * A derived optimizer (CRTP) adds `step()` and whatever state it needs:
 *
 *     template<typename T>
 *     class sgd : public optimizer_base<sgd<T>, T, sgd_config<T>> { ... };
 *
 * The base stores non-owning pointers to the parameters. The parameters must outlive the optimizer.
 */

#include <cmath>
#include <vector>

#include <cognitive/log/report.hpp>           // log::raise

#include <cognitive/autograd/mode.hpp>
#include <cognitive/tensor/tensor.hpp>

namespace cognitive::learn::optimizer {
    /**
     * @brief Common state and behavior of optimizers.
     * @tparam Derived the optimizer class itself (CRTP).
     * @tparam T       element type of the parameters.
     * @tparam Config  config type, must satisfy `optimizer_config_like`.
     */
    template<typename Derived, typename T, typename Config>
    class optimizer_base {
        public:
        /// Element type of the parameters (checked by `optimizer_like`).
        using value_type = T;
        /// Config type this optimizer is built from (checked by `optimizer_like`).
        using config_type = Config;

        /// @param config hyperparameters, copied.
        explicit optimizer_base(const Config& config) : config_(config) {
            const T lr = config.learning_rate;
            if (!(lr > T{0}) || !std::isfinite(lr)) log::raise<log::code::learning_rate_invalid>("optimizer", lr);
        }

        /**
         * @brief Registers a parameter to update.
         * @param param parameter tensor. The optimizer keeps a pointer, so it must outlive the optimizer.
         */
        void add_param(tensor<T>& param) {
            params_.push_back(&param);
        }

        /// Clears the gradient of every registered parameter.
        void zero_grad() {
            for (tensor<T>* p : params_) p->zero_grad();
        }

        /// The hyperparameters this optimizer was built with.
        const Config& config() const noexcept { return config_; }

        protected:
        /// Turns autograd off for its lifetime and restores the previous state.
        class no_grad_guard {
            public:
            no_grad_guard() : was_enabled_(autograd::is_grad_enabled()) { autograd::set_grad_enabled(false); }
            ~no_grad_guard() { autograd::set_grad_enabled(was_enabled_); }
            no_grad_guard(const no_grad_guard&) = delete;
            no_grad_guard& operator=(const no_grad_guard&) = delete;
            private:
            bool was_enabled_;
        };

        /// Hyperparameters, copied at construction.
        Config config_;
        /// Non-owning pointers to the registered parameters, in registration order.
        std::vector<tensor<T>*> params_;
    };
}