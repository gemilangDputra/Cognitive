#pragma once

/**
 * @file regression/lasso_regressor.hpp
 * @brief Lasso regression: the elastic net with only the L1 penalty.
 *
 *     lasso_regressor<double> lasso({.alpha = 0.1});
 *     lasso.fit(x, y);
 *     auto y_pred = lasso.predict(x_new);
 *
 * Minimises (1 / (2 n)) * ||y - x w - b||^2 + alpha * ||w||_1, the same scaling as scikit-learn.
 * Weights of weak features become exactly zero. The fit runs on the host.
 */

#include <cstddef>

#include <cognitive_learn/regression/elastic_net_regressor.hpp>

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
    class lasso_regressor : public elastic_net_regressor<T, D> {
        public:
        explicit lasso_regressor(lasso_options<T> o = {})
            : elastic_net_regressor<T, D>({o.alpha, T{1}, o.fit_intercept, o.max_iter, o.tol}, "lasso_regressor") {}
    };
}
