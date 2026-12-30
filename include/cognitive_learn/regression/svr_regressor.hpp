#pragma once

/**
 * @file regression/svr_regressor.hpp
 * @brief Epsilon support vector regression, solved by SMO as in LIBSVM.
 *
 *     svr_regressor<double> svr({.kernel = svr_kernel::rbf, .C = 10.0, .epsilon = 0.1});
 *     svr.fit(x, y);
 *     auto y_pred = svr.predict(x_new);
 *
 * Errors below `epsilon` cost nothing; larger ones cost `C` per unit. Kernels:
 *     linear      <a, b>
 *     rbf         exp(-gamma ||a - b||^2)
 *     polynomial  (gamma <a, b> + coef0)^degree
 * `gamma = 0` means 1 / (features * variance of x). Scale the features first.
 * Kernel rows are computed when first needed and kept, so memory can reach samples^2 values.
 * Runs on the host: device tensors are copied there and back.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

#include <cognitive_learn/common/smo.hpp>
#include <cognitive_learn/regression/tree_data.hpp>

namespace cognitive::learn::regression {
    /// Kernel of `svr_regressor`.
    using svr_kernel = cognitive::learn::svm_kernel;

    /// Hyperparameters of `svr_regressor`.
    struct svr_options {
        svr_kernel kernel = svr_kernel::rbf;
        /// Cost of errors, greater than 0.
        double C = 1.0;
        /// Half width of the free tube, 0 or greater.
        double epsilon = 0.1;
        /// Kernel coefficient, 0 or greater. Zero means 1 / (features * variance of x).
        double gamma = 0.0;
        /// Degree of the polynomial kernel.
        unsigned degree = 3;
        double coef0 = 0.0;
        /// Largest violation of the optimality conditions that is accepted, greater than 0.
        double tol = 1e-3;
        /// Largest number of SMO steps.
        std::size_t max_iter = 1'000'000;
    };

    /**
     * @brief Support vector regressor.
     * @tparam T floating-point element type.
     * @tparam D device of the tensors.
     */
    template<class T, device::kind D = device::kind::cpu>
    requires properties::fractional_number<T>
    class svr_regressor {
        public:
        explicit svr_regressor(svr_options options = {}) : options_(options) {
            constexpr auto where = "svr_regressor()";
            if (!(options_.C > 0.0)) {
                log::raise<log::code::regressor_option_range>(where, "C", "greater than 0", options_.C);
            }
            if (!(options_.tol > 0.0)) {
                log::raise<log::code::regressor_option_range>(where, "tol", "greater than 0", options_.tol);
            }
            if (!(options_.epsilon >= 0.0)) {
                log::raise<log::code::regressor_option>(where, "epsilon", 0, options_.epsilon);
            }
            if (!(options_.gamma >= 0.0)) {
                log::raise<log::code::regressor_option>(where, "gamma", 0, options_.gamma);
            }
            if (options_.max_iter < 1) {
                log::raise<log::code::regressor_option>(where, "max_iter", 1, options_.max_iter);
            }
        }

        /// Fits x (samples, features) to y (samples) or (samples, 1).
        void fit(const tensor<T, D>& x, const tensor<T, D>& y) {
            const auto data = detail::read_training(x, y, "svr_regressor::fit()");
            const std::size_t n = data.rows, d = data.features;
            const double gamma = options_.gamma > 0.0 ? options_.gamma
                                                      : cognitive::learn::svm::scale_gamma(data.x, d);

            // The dual has 2n variables: alpha (sign +1) then alpha* (sign -1), each in [0, C].
            std::vector<double> p(2 * n);
            for (std::size_t i = 0; i < n; ++i) {
                const double target = static_cast<double>(data.y[i]);
                p[i] = options_.epsilon - target;
                p[n + i] = options_.epsilon + target;
            }
            cognitive::learn::svm::kernel_cache<T> cache(data.x, n, d, kernel(gamma));
            const auto result = cognitive::learn::svm::solve_smo(
                cache, std::move(p), [n](std::size_t t) { return t < n ? 1.0 : -1.0; }, options_.C, options_.tol,
                options_.max_iter);
            if (!result.converged) {
                log::warn<log::code::regressor_no_convergence>("svr_regressor::fit()", result.iterations);
            }

            std::vector<T> support;
            std::vector<double> weights;
            for (std::size_t i = 0; i < n; ++i) {
                const double weight = result.a[i] - result.a[n + i];
                if (weight == 0.0) continue;
                weights.push_back(weight);
                support.insert(support.end(), data.x.begin() + i * d, data.x.begin() + (i + 1) * d);
            }
            support_ = std::move(support);
            weights_ = std::move(weights);
            offset_ = -result.rho;
            gamma_ = gamma;
            features_ = d;
        }

        /// Predictions of shape (samples).
        tensor<T, D> predict(const tensor<T, D>& x) const {
            constexpr auto where = "svr_regressor::predict()";
            if (!fitted()) log::raise<log::code::regressor_not_fitted>(where);
            const auto data = detail::read_query(x, features_, where);
            std::vector<T> out(data.rows);
            const auto k = kernel(gamma_);
            for (std::size_t q = 0; q < data.rows; ++q) {
                double sum = offset_;
                for (std::size_t s = 0; s < weights_.size(); ++s) {
                    sum += weights_[s] * k(data.x.data() + q * features_, support_.data() + s * features_, features_);
                }
                out[q] = static_cast<T>(sum);
            }
            return tensor<T, D>::from_flat({data.rows}, out);
        }

        bool fitted() const { return features_ != 0; }
        /// Training samples with a non-zero weight.
        std::size_t support_count() const { return weights_.size(); }

        private:
        cognitive::learn::svm::kernel_params kernel(double gamma) const {
            return {options_.kernel, gamma, options_.degree, options_.coef0};
        }

        svr_options options_;
        std::vector<T> support_;
        std::vector<double> weights_;
        double offset_ = 0.0;
        double gamma_ = 0.0;
        std::size_t features_ = 0;
    };
}
