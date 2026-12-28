#pragma once

/**
 * @file regression/ridge_regressor.hpp
 * @brief Ridge regression: least squares with an L2 penalty.
 *
 *     ridge_regressor<double> ridge({.alpha = 1.0});
 *     ridge.fit(x, y);
 *     auto y_pred = ridge.predict(x_new);
 *
 * Minimises ||y - x w - b||^2 + alpha * ||w||^2. The intercept is not penalised: x and y are
 * centred, then (x^T x + alpha I) w = x^T y is solved on the device of the tensors.
 * With alpha = 0 and dependent features the system is singular and `solve` reports it.
 */

#include <optional>
#include <utility>

#include <cognitive_learn/regression/tree_data.hpp>

namespace cognitive::learn::regression {
    /// Hyperparameters of `ridge_regressor`.
    template<class T>
    struct ridge_options {
        /// Penalty strength, 0 or greater.
        T alpha = T{1};
        /// Whether to fit the intercept `b`.
        bool fit_intercept = true;
    };

    /**
     * @brief Ridge regression model.
     * @tparam T floating-point element type.
     * @tparam D device of the tensors.
     */
    template<class T, device::kind D = device::kind::cpu>
    requires properties::fractional_number<T>
    class ridge_regressor {
        public:
        explicit ridge_regressor(ridge_options<T> options = {}) : options_(options) {
            if (!(options_.alpha >= T{0})) {
                log::raise<log::code::regressor_option>("ridge_regressor()", "alpha", 0, options_.alpha);
            }
        }

        /// Fits x (samples, features) to y (samples) or (samples, 1).
        void fit(const tensor<T, D>& x, const tensor<T, D>& y) {
            // Shape and NaN/Inf checks; nothing changes if they fail.
            detail::read_training(x, y, "ridge_regressor::fit()");

            const std::size_t n = x.shape()[0];
            const std::size_t d = x.shape()[1];
            tensor<T, D> a = x;
            tensor<T, D> target = y.reshape({static_cast<std::ptrdiff_t>(n)});
            tensor<T, D> x_mean = tensor<T, D>::zeros({d});
            T y_mean = T{0};
            if (options_.fit_intercept) {
                x_mean = x.mean(0);
                y_mean = target.mean().at({});
                a = x - x_mean;
                target = target - y_mean;
            }

            const tensor<T, D> at = a.transpose(0, 1);
            std::vector<T> penalty(d * d, T{0});
            for (std::size_t i = 0; i < d; ++i) penalty[i * d + i] = options_.alpha;
            const tensor<T, D> gram = at.matmul(a) + tensor<T, D>::from_flat({d, d}, penalty);
            tensor<T, D> w = gram.solve(at.matmul(target));

            intercept_ = y_mean - x_mean.matmul(w).at({});
            coef_ = std::move(w);
        }

        /// Predictions of shape (samples).
        tensor<T, D> predict(const tensor<T, D>& x) const {
            constexpr auto where = "ridge_regressor::predict()";
            const tensor<T, D>& w = fitted_coef(where);
            if (x.ndim() != 2) {
                log::raise<log::code::regressor_input_rank>(where, x.ndim(), shape_text(x.shape()));
            }
            if (x.shape()[1] != w.shape()[0]) {
                log::raise<log::code::regressor_features>(where, w.shape()[0], x.shape()[1]);
            }
            return x.matmul(w) + intercept_;
        }

        const tensor<T, D>& coef() const { return fitted_coef("ridge_regressor::coef()"); }
        T intercept() const { return intercept_; }
        bool fitted() const { return coef_.has_value(); }

        private:
        const tensor<T, D>& fitted_coef(std::string_view where) const {
            if (!coef_) log::raise<log::code::regressor_not_fitted>(where);
            return *coef_;
        }

        ridge_options<T> options_;
        std::optional<tensor<T, D>> coef_;
        T intercept_ = T{0};
    };
}
