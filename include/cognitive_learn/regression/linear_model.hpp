#pragma once

/**
 * @file regression/linear_model.hpp
 * @brief `predict`, `coef` and `intercept` shared by the linear regressors: y_hat = x * w + b.
 */

#include <optional>
#include <string>
#include <string_view>

#include <cognitive_learn/regression/tree_data.hpp>

namespace cognitive::learn::regression {
    /// Common surface of the linear regression models.
    template<class T, device::kind D>
    class linear_model {
        public:
        /**
         * @brief Predicts the targets.
         * @param x inputs of shape (samples, features).
         * @return predictions of shape (samples).
         */
        tensor<T, D> predict(const tensor<T, D>& x) const {
            const std::string at = where("::predict()");
            const tensor<T, D>& w = fitted_coef(at);
            if (x.ndim() != 2) {
                log::raise<log::code::regressor_input_rank>(at, x.ndim(), shape_text(x.shape()));
            }
            if (x.shape()[1] != w.shape()[0]) {
                log::raise<log::code::regressor_features>(at, w.shape()[0], x.shape()[1]);
            }
            return x.matmul(w) + intercept_;
        }

        /// Weights `w`, shape (features).
        const tensor<T, D>& coef() const { return fitted_coef(where("::coef()")); }

        /// Intercept `b`, zero when `fit_intercept` is false.
        T intercept() const { return intercept_; }

        /// True once `fit` has succeeded.
        bool fitted() const { return coef_.has_value(); }

        protected:
        /// @param name class name for error messages, a string literal.
        explicit linear_model(std::string_view name) : name_(name) {}

        std::string where(std::string_view function) const { return std::string(name_) + std::string(function); }

        /// Learned weights; empty until `fit` succeeds.
        std::optional<tensor<T, D>> coef_;
        /// Learned intercept.
        T intercept_ = T{0};

        private:
        const tensor<T, D>& fitted_coef(std::string_view at) const {
            if (!coef_) log::raise<log::code::regressor_not_fitted>(at);
            return *coef_;
        }

        std::string_view name_;
    };
}
