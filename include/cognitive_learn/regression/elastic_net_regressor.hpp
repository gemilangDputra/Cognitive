#pragma once

/**
 * @file regression/elastic_net_regressor.hpp
 * @brief Elastic net: least squares with L1 and L2 penalties, by coordinate descent.
 *
 *     elastic_net_regressor<double> model({.alpha = 0.1, .l1_ratio = 0.5});
 *     model.fit(x, y);
 *     auto y_pred = model.predict(x_new);
 *
 * Minimises (1 / (2 n)) * ||y - x w - b||^2 + alpha * l1_ratio * ||w||_1
 *           + alpha * (1 - l1_ratio) / 2 * ||w||^2, the same scaling as scikit-learn.
 * `l1_ratio = 1` is the lasso. Coordinate updates depend on each other,
 * so the fit runs on the host: device tensors are copied there and back.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string_view>
#include <vector>

#include <cognitive_learn/regression/linear_model.hpp>

namespace cognitive::learn::regression {
    /// Hyperparameters of `elastic_net_regressor`.
    template<class T>
    struct elastic_net_options {
        /// Penalty strength, 0 or greater.
        T alpha = T{1};
        /// Share of the L1 penalty, in [0, 1].
        T l1_ratio = T{0.5};
        /// Whether to fit the intercept `b`.
        bool fit_intercept = true;
        /// Largest number of passes over the features.
        std::size_t max_iter = 1000;
        /// Stop when no weight moves more than `tol` times the largest weight.
        T tol = T{1e-4};
    };

    /**
     * @brief Elastic net regression model.
     * @tparam T floating-point element type.
     * @tparam D device of the tensors.
     */
    template<class T, device::kind D = device::kind::cpu>
    requires properties::fractional_number<T>
    class elastic_net_regressor : public linear_model<T, D> {
        public:
        explicit elastic_net_regressor(elastic_net_options<T> options = {})
            : elastic_net_regressor(options, "elastic_net_regressor") {}

        /// Fits x (samples, features) to y (samples) or (samples, 1).
        void fit(const tensor<T, D>& x, const tensor<T, D>& y) {
            const auto data = detail::read_training(x, y, this->where("::fit()"));
            const std::size_t n = data.rows;
            const std::size_t d = data.features;
            const T count = static_cast<T>(n);
            const T l1 = options_.alpha * options_.l1_ratio;
            const T l2 = options_.alpha - l1;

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

                    const T shrunk = std::max(std::abs(rho) - l1, T{0});
                    const T updated = std::copysign(shrunk, rho) / (scale[j] + l2);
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
                log::warn<log::code::regressor_no_convergence>(this->where("::fit()"), iter);
            }

            T b = y_mean;
            for (std::size_t j = 0; j < d; ++j) b -= x_mean[j] * w[j];
            this->coef_ = tensor<T, D>::from_flat({d}, w);
            this->intercept_ = b;
            iterations_ = iter;
        }

        /// Passes over the features in the last `fit`.
        std::size_t iterations() const { return iterations_; }

        protected:
        /// @param name class name for error messages, a string literal.
        elastic_net_regressor(elastic_net_options<T> options, std::string_view name)
            : linear_model<T, D>(name), options_(options) {
            const auto at = this->where("()");
            if (!(options_.alpha >= T{0})) {
                log::raise<log::code::regressor_option>(at, "alpha", 0, options_.alpha);
            }
            if (!(options_.l1_ratio >= T{0} && options_.l1_ratio <= T{1})) {
                log::raise<log::code::regressor_option_range>(at, "l1_ratio", "in [0, 1]", options_.l1_ratio);
            }
            if (!(options_.tol >= T{0})) {
                log::raise<log::code::regressor_option>(at, "tol", 0, options_.tol);
            }
            if (options_.max_iter < 1) {
                log::raise<log::code::regressor_option>(at, "max_iter", 1, options_.max_iter);
            }
        }

        private:
        elastic_net_options<T> options_;
        std::size_t iterations_ = 0;
    };
}
