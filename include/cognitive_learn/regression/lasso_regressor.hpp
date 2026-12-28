#pragma once

/**
 * @file regression/lasso_regressor.hpp
 * @brief Lasso regression: least squares with an L1 penalty, by coordinate descent.
 *
 *     lasso_regressor<double> lasso({.alpha = 0.1});
 *     lasso.fit(x, y);
 *     auto y_pred = lasso.predict(x_new);
 *
 * Minimises (1 / (2 n)) * ||y - x w - b||^2 + alpha * ||w||_1, the same scaling as scikit-learn.
 * Weights of weak features become exactly zero. Coordinate updates depend on each other,
 * so the fit runs on the host: device tensors are copied there and back.
 */

#include <algorithm>
#include <cmath>
#include <optional>
#include <utility>
#include <vector>

#include <cognitive_learn/regression/tree_data.hpp>

namespace cognitive::learn::regression {
    /// Hyperparameters of `lasso_regressor`.
    template<class T>
    struct lasso_options {
        /// Penalty strength, 0 or greater.
        T alpha = T{1};
        /// Whether to fit the intercept `b`.
        bool fit_intercept = true;
        /// Largest number of passes over the features.
        std::size_t max_iter = 1000;
        /// Stop when no weight moves more than `tol` times the largest weight.
        T tol = T{1e-4};
    };

    /**
     * @brief Lasso regression model.
     * @tparam T floating-point element type.
     * @tparam D device of the tensors.
     */
    template<class T, device::kind D = device::kind::cpu>
    requires properties::fractional_number<T>
    class lasso_regressor {
        public:
        explicit lasso_regressor(lasso_options<T> options = {}) : options_(options) {
            constexpr auto where = "lasso_regressor()";
            if (!(options_.alpha >= T{0})) {
                log::raise<log::code::regressor_option>(where, "alpha", 0, options_.alpha);
            }
            if (!(options_.tol >= T{0})) {
                log::raise<log::code::regressor_option>(where, "tol", 0, options_.tol);
            }
            if (options_.max_iter < 1) {
                log::raise<log::code::regressor_option>(where, "max_iter", 1, options_.max_iter);
            }
        }

        /// Fits x (samples, features) to y (samples) or (samples, 1).
        void fit(const tensor<T, D>& x, const tensor<T, D>& y) {
            auto data = detail::read_training(x, y, "lasso_regressor::fit()");
            const std::size_t n = data.rows;
            const std::size_t d = data.features;
            const T count = static_cast<T>(n);

            std::vector<T> x_mean(d, T{0});
            T y_mean = T{0};
            if (options_.fit_intercept) {
                for (std::size_t i = 0; i < n; ++i) {
                    for (std::size_t j = 0; j < d; ++j) x_mean[j] += data.x[i * d + j] / count;
                    y_mean += data.y[i] / count;
                }
            }

            // Column-major centred copy; the residual starts at y because w = 0.
            std::vector<T> columns(n * d), residual(n), scale(d, T{0}), w(d, T{0});
            for (std::size_t i = 0; i < n; ++i) {
                residual[i] = data.y[i] - y_mean;
                for (std::size_t j = 0; j < d; ++j) {
                    const T value = data.x[i * d + j] - x_mean[j];
                    columns[j * n + i] = value;
                    scale[j] += value * value / count;
                }
            }

            std::size_t iter = 0;
            bool converged = false;
            while (!converged && iter < options_.max_iter) {
                ++iter;
                T largest_step = T{0};
                T largest_weight = T{0};
                for (std::size_t j = 0; j < d; ++j) {
                    if (scale[j] == T{0}) continue;   // constant column
                    const T* column = columns.data() + j * n;
                    T rho = T{0};
                    for (std::size_t i = 0; i < n; ++i) rho += column[i] * residual[i];
                    rho = rho / count + scale[j] * w[j];

                    const T shrunk = std::max(std::abs(rho) - options_.alpha, T{0});
                    const T updated = std::copysign(shrunk, rho) / scale[j];
                    const T step = updated - w[j];
                    if (step != T{0}) {
                        for (std::size_t i = 0; i < n; ++i) residual[i] -= step * column[i];
                        w[j] = updated;
                    }
                    largest_step = std::max(largest_step, std::abs(step));
                    largest_weight = std::max(largest_weight, std::abs(updated));
                }
                converged = largest_step <= options_.tol * largest_weight;
            }
            if (!converged) {
                log::warn<log::code::regressor_no_convergence>("lasso_regressor::fit()", iter);
            }

            T b = y_mean;
            for (std::size_t j = 0; j < d; ++j) b -= x_mean[j] * w[j];
            coef_ = tensor<T, D>::from_flat({d}, w);
            intercept_ = b;
            iterations_ = iter;
        }

        /// Predictions of shape (samples).
        tensor<T, D> predict(const tensor<T, D>& x) const {
            constexpr auto where = "lasso_regressor::predict()";
            const tensor<T, D>& w = fitted_coef(where);
            if (x.ndim() != 2) {
                log::raise<log::code::regressor_input_rank>(where, x.ndim(), shape_text(x.shape()));
            }
            if (x.shape()[1] != w.shape()[0]) {
                log::raise<log::code::regressor_features>(where, w.shape()[0], x.shape()[1]);
            }
            return x.matmul(w) + intercept_;
        }

        const tensor<T, D>& coef() const { return fitted_coef("lasso_regressor::coef()"); }
        T intercept() const { return intercept_; }
        bool fitted() const { return coef_.has_value(); }
        /// Passes over the features in the last `fit`.
        std::size_t iterations() const { return iterations_; }

        private:
        const tensor<T, D>& fitted_coef(std::string_view where) const {
            if (!coef_) log::raise<log::code::regressor_not_fitted>(where);
            return *coef_;
        }

        lasso_options<T> options_;
        std::optional<tensor<T, D>> coef_;
        T intercept_ = T{0};
        std::size_t iterations_ = 0;
    };
}
