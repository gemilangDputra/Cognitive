#pragma once

/**
 * @file regression/linear_regressor.hpp
 * @brief Linear regression, solved in closed form or by gradient descent.
 *
 *     linear_regressor<double> reg;                      // closed form
 *     reg.fit(x, y);                                     // x: (samples, features), y: (samples)
 *     auto y_pred = reg.predict(x_new);
 *
 *     linear_regressor<double> gd({.solver = linear_regressor_solver::gradient_descent,
 *                                  .learning_rate = 0.05, .epochs = 500});
 *
 * Model: y_hat = x * w + b. Gradient descent, per epoch, full batch of n samples:
 *     err = y_hat - y
 *     loss = mean(err^2)                               recorded before the update
 *     w <- w - lr * (2 / n) * x^T * err
 *     b <- b - lr * (2 / n) * sum(err)                 only when fit_intercept
 *
 * `fit` replaces the previous model, and the inputs are checked before any state changes.
 */

#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

#include <cognitive/geometry/text.hpp>
#include <cognitive/tensor/tensor.hpp>
#include <cognitive/tensor/tensor_opencl.hpp>   // empty without OpenCL
#include <cognitive_learn/module.hpp>

namespace cognitive::learn::regression {
    /// Solvers of `linear_regressor`.
    enum class linear_regressor_solver { closed_form, gradient_descent };

    /**
     * @brief Hyperparameters of `linear_regressor`.
     * @tparam T element type of the model.
     */
    template<class T>
    struct linear_regressor_options {
        /// Solver used by `fit`.
        linear_regressor_solver solver = linear_regressor_solver::closed_form;
        /// Whether to fit the intercept `b`. False forces `b = 0`.
        bool fit_intercept = true;
        /// Step size, gradient descent only. Must be greater than 0.
        T learning_rate = T{0.01};
        /// Number of full-batch updates, gradient descent only.
        std::size_t epochs = 1;
    };

    /**
     * @brief Linear regression model.
     * @tparam T floating-point element type.
     * @tparam D device of the tensors.
     */
    template<class T, device::kind D = device::kind::cpu>
    requires properties::fractional_number<T>
    class linear_regressor {
        public:
        /**
         * @brief Creates an unfitted regressor.
         * @param options solver and its hyperparameters.
         */
        explicit linear_regressor(linear_regressor_options<T> options = {}) : options_(options) {
            if (options_.solver == linear_regressor_solver::gradient_descent &&
                !(options_.learning_rate > T{0})) {
                log::raise<log::code::learning_rate_invalid>("linear_regressor()", options_.learning_rate);
            }
        }

        /**
         * @brief Fits the model, replacing any previous result.
         * @param x inputs of shape (samples, features).
         * @param y targets of shape (samples) or (samples, 1).
         */
        void fit(const tensor<T, D>& x, const tensor<T, D>& y) {
            check_fit_inputs(x, y);
            const tensor<T, D> target = y.reshape({static_cast<std::ptrdiff_t>(x.shape()[0])});

            coef_.reset();
            intercept_ = T{0};
            loss_history_.reset();

            if (options_.solver == linear_regressor_solver::closed_form) {
                fit_closed_form(x, target);
            } else {
                fit_gradient_descent(x, target);
            }
        }

        /**
         * @brief Predicts the targets.
         * @param x inputs of shape (samples, features).
         * @return predictions of shape (samples).
         */
        tensor<T, D> predict(const tensor<T, D>& x) const {
            const tensor<T, D>& w = fitted_coef("linear_regressor::predict()");
            if (x.ndim() != 2) {
                log::raise<log::code::regressor_input_rank>(
                    "linear_regressor::predict()", x.ndim(), shape_text(x.shape()));
            }
            if (x.shape()[1] != w.shape()[0]) {
                log::raise<log::code::regressor_features>(
                    "linear_regressor::predict()", w.shape()[0], x.shape()[1]);
            }
            return x.matmul(w) + intercept_;
        }

        /// Weights `w`, shape (features).
        const tensor<T, D>& coef() const { return fitted_coef("linear_regressor::coef()"); }

        /// Intercept `b`, zero when `fit_intercept` is false.
        T intercept() const { return intercept_; }

        /// True once `fit` has succeeded.
        bool fitted() const { return coef_.has_value(); }

        /// MSE per epoch for gradient descent, `std::nullopt` for closed form.
        const std::optional<std::vector<T>>& loss_history() const { return loss_history_; }

        private:
        const tensor<T, D>& fitted_coef(std::string_view where) const {
            if (!coef_) log::raise<log::code::regressor_not_fitted>(where);
            return *coef_;
        }

        /// Checks the shapes before any state changes.
        void check_fit_inputs(const tensor<T, D>& x, const tensor<T, D>& y) const {
            if (x.ndim() != 2) {
                log::raise<log::code::regressor_input_rank>(
                    "linear_regressor::fit()", x.ndim(), shape_text(x.shape()));
            }
            if (!(y.ndim() == 1 || (y.ndim() == 2 && y.shape()[1] == 1))) {
                log::raise<log::code::regressor_target_shape>(
                    "linear_regressor::fit()", shape_text(y.shape()));
            }
            if (y.shape()[0] != x.shape()[0]) {
                log::raise<log::code::regressor_samples>(
                    "linear_regressor::fit()", x.shape()[0], y.shape()[0]);
            }
            if (x.shape()[0] == 0) log::raise<log::code::trainer_no_samples>("linear_regressor::fit()");
        }

        /// Least squares on [x | 1], so theta = [w, b].
        void fit_closed_form(const tensor<T, D>& x, const tensor<T, D>& y) {
            if (!options_.fit_intercept) {
                coef_ = lstsq(x, y).solution;
                return;
            }
            const std::size_t n = x.shape()[0];
            const std::size_t d = x.shape()[1];
            const tensor<T, D> a = x.cat(tensor<T, D>::ones({n, 1}), 1);
            const tensor<T, D> theta = lstsq(a, y).solution;

            coef_ = theta.slice(0, 0, d).copy();
            intercept_ = theta.at({d});
        }

        /// Full-batch gradient descent for `epochs` updates.
        void fit_gradient_descent(const tensor<T, D>& x, const tensor<T, D>& y) {
            const std::size_t n = x.shape()[0];
            const std::size_t d = x.shape()[1];
            const T scale = T{2} / static_cast<T>(n);
            const tensor<T, D> xt = x.transpose(0, 1);

            tensor<T, D> w = tensor<T, D>::zeros({d});
            T b = T{0};
            std::vector<T> history;
            history.reserve(options_.epochs);

            for (std::size_t e = 0; e < options_.epochs; ++e) {
                const tensor<T, D> err = x.matmul(w) + b - y;
                history.push_back((err * err).mean().at({}));

                w = w - xt.matmul(err) * (options_.learning_rate * scale);
                if (options_.fit_intercept) b -= options_.learning_rate * scale * err.sum().at({});
            }
            coef_ = std::move(w);
            intercept_ = b;
            loss_history_ = std::move(history);
        }

        /// Hyperparameters.
        linear_regressor_options<T> options_;
        /// Learned weights; empty until `fit` succeeds.
        std::optional<tensor<T, D>> coef_;
        /// Learned intercept.
        T intercept_ = T{0};
        /// MSE per epoch, gradient descent only.
        std::optional<std::vector<T>> loss_history_;
    };
}
