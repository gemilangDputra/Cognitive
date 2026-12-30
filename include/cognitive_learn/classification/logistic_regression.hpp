#pragma once

/**
 * @file classification/logistic_regression.hpp
 * @brief Logistic regression with an L2 penalty, solved by L-BFGS.
 *
 *     logistic_regression<double> model({.C = 1.0});
 *     model.fit(x, y);                       // y: class indices, at least 2 classes
 *     auto labels = model.predict(x_new);
 *     auto proba = model.predict_proba(x_new);
 *
 * Minimises mean(log loss) + ||w||^2 / (2 C n), the same objective as scikit-learn.
 * Two classes use one weight vector and the sigmoid; more classes use softmax. The intercept is
 * not penalised. Runs on the host: device tensors are copied there and back.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

#include <cognitive_learn/classification/classifier_base.hpp>
#include <cognitive_learn/common/lbfgs.hpp>

namespace cognitive::learn::classification {
    /// Hyperparameters of `logistic_regression`.
    struct logistic_regression_options {
        /// Inverse of the penalty strength, greater than 0.
        double C = 1.0;
        bool fit_intercept = true;
        std::size_t max_iter = 100;
        /// Stop when no gradient entry is larger than this.
        double tol = 1e-4;
    };

    /**
     * @brief Logistic regression classifier.
     * @tparam T floating-point element type.
     * @tparam D device of the tensors.
     */
    template<class T, device::kind D = device::kind::cpu>
    requires properties::fractional_number<T>
    class logistic_regression : public classifier_base<logistic_regression<T, D>, T, D> {
        using base = classifier_base<logistic_regression<T, D>, T, D>;
        friend base;

        public:
        explicit logistic_regression(logistic_regression_options options = {})
            : base("logistic_regression"), options_(options) {
            constexpr auto where = "logistic_regression()";
            if (!(options_.C > 0.0)) {
                log::raise<log::code::regressor_option_range>(where, "C", "greater than 0", options_.C);
            }
            if (!(options_.tol >= 0.0)) log::raise<log::code::regressor_option>(where, "tol", 0, options_.tol);
            if (options_.max_iter < 1) {
                log::raise<log::code::regressor_option>(where, "max_iter", 1, options_.max_iter);
            }
        }

        /// Fits x (samples, features) to class indices y (samples) or (samples, 1).
        void fit(const tensor<T, D>& x, const tensor<T, D>& y) {
            constexpr auto where = "logistic_regression::fit()";
            const auto table = detail::read_labelled(x, y, where);
            const auto& data = table.data;
            const std::size_t n = data.rows, d = data.features, classes = table.classes;
            if (classes < 2) log::raise<log::code::classifier_one_class>(where);

            const std::size_t outputs = classes == 2 ? 1 : classes;
            const std::size_t width = d + 1;   // weights, then the intercept
            const double inverse_n = 1.0 / static_cast<double>(n);
            std::vector<double> scores(outputs);

            const auto objective = [&](const std::vector<double>& w, std::vector<double>& g) {
                std::fill(g.begin(), g.end(), 0.0);
                double loss = 0.0;
                for (std::size_t i = 0; i < n; ++i) {
                    const T* row = data.x.data() + i * d;
                    raw_scores(w, row, d, scores);
                    const std::size_t label = table.labels[i];
                    if (outputs == 1) {
                        const double z = scores[0];
                        // log(1 + e^z) - y z
                        loss += std::max(z, 0.0) + std::log1p(std::exp(-std::abs(z))) - (label == 1 ? z : 0.0);
                        scores[0] = detail::sigmoid(z) - (label == 1 ? 1.0 : 0.0);
                    } else {
                        const double top = *std::max_element(scores.begin(), scores.end());
                        double sum = 0.0;
                        for (const double s : scores) sum += std::exp(s - top);
                        loss += top + std::log(sum) - scores[label];
                        detail::softmax(scores);
                        scores[label] -= 1.0;
                    }
                    for (std::size_t c = 0; c < outputs; ++c) {
                        const double error = scores[c] * inverse_n;
                        double* gradient = g.data() + c * width;
                        for (std::size_t j = 0; j < d; ++j) gradient[j] += error * static_cast<double>(row[j]);
                        if (options_.fit_intercept) gradient[d] += error;
                    }
                }
                loss *= inverse_n;
                const double penalty = inverse_n / options_.C;
                for (std::size_t c = 0; c < outputs; ++c) {
                    for (std::size_t j = 0; j < d; ++j) {
                        const double value = w[c * width + j];
                        loss += 0.5 * penalty * value * value;
                        g[c * width + j] += penalty * value;
                    }
                }
                return loss;
            };

            std::vector<double> w(outputs * width, 0.0);
            const auto result = cognitive::learn::detail::lbfgs(w, objective, options_.max_iter, options_.tol);
            if (!result.converged) {
                log::warn<log::code::regressor_no_convergence>(where, result.iterations);
            }
            weights_ = std::move(w);
            iterations_ = result.iterations;
            this->set_fitted(d, classes);
        }

        /// Weights, shape (1, features) for two classes, else (classes, features).
        tensor<T, D> coef() const {
            const std::size_t outputs = require_outputs("logistic_regression::coef()");
            std::vector<T> out;
            out.reserve(outputs * this->features_);
            for (std::size_t c = 0; c < outputs; ++c) {
                for (std::size_t j = 0; j < this->features_; ++j) {
                    out.push_back(static_cast<T>(weights_[c * (this->features_ + 1) + j]));
                }
            }
            return tensor<T, D>::from_flat({outputs, this->features_}, out);
        }

        /// Intercepts, shape (1) or (classes).
        tensor<T, D> intercept() const {
            const std::size_t outputs = require_outputs("logistic_regression::intercept()");
            std::vector<T> out;
            out.reserve(outputs);
            for (std::size_t c = 0; c < outputs; ++c) {
                out.push_back(static_cast<T>(weights_[c * (this->features_ + 1) + this->features_]));
            }
            return tensor<T, D>::from_flat({outputs}, out);
        }

        /// Iterations of the last `fit`.
        std::size_t iterations() const { return iterations_; }

        private:
        std::size_t require_outputs(std::string_view where) const {
            if (!this->fitted()) log::raise<log::code::regressor_not_fitted>(where);
            return this->classes_ == 2 ? 1 : this->classes_;
        }

        static void raw_scores(const std::vector<double>& w, const T* row, std::size_t d,
                               std::vector<double>& out) {
            for (std::size_t c = 0; c < out.size(); ++c) {
                const double* weights = w.data() + c * (d + 1);
                double z = weights[d];
                for (std::size_t j = 0; j < d; ++j) z += weights[j] * static_cast<double>(row[j]);
                out[c] = z;
            }
        }

        void probabilities(const regression::detail::table<T>& data, std::vector<T>& out) const {
            const std::size_t classes = this->classes_;
            std::vector<double> scores(classes == 2 ? 1 : classes);
            for (std::size_t i = 0; i < data.rows; ++i) {
                raw_scores(weights_, data.x.data() + i * data.features, data.features, scores);
                if (classes == 2) {
                    const double p = detail::sigmoid(scores[0]);
                    out[2 * i] = static_cast<T>(1.0 - p);
                    out[2 * i + 1] = static_cast<T>(p);
                    continue;
                }
                detail::softmax(scores);
                for (std::size_t c = 0; c < classes; ++c) out[i * classes + c] = static_cast<T>(scores[c]);
            }
        }

        logistic_regression_options options_;
        std::vector<double> weights_;
        std::size_t iterations_ = 0;
    };
}
