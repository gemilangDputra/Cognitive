#pragma once

/**
 * @file classification/gaussian_nb_classifier.hpp
 * @brief Gaussian naive Bayes.
 *
 *     gaussian_nb_classifier<double> nb;
 *     nb.fit(x, y);
 *     auto labels = nb.predict(x_new);
 *     auto proba = nb.predict_proba(x_new);
 *
 * Each feature is a normal distribution per class, independent of the others. Every variance gets
 * `var_smoothing` times the largest feature variance, as in scikit-learn. A class index with no
 * sample has probability 0.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <utility>
#include <vector>

#include <cognitive_learn/classification/classifier_base.hpp>

namespace cognitive::learn::classification {
    /// Hyperparameters of `gaussian_nb_classifier`.
    struct gaussian_nb_options {
        /// Share of the largest feature variance added to every variance, 0 or greater.
        double var_smoothing = 1e-9;
    };

    /**
     * @brief Gaussian naive Bayes classifier.
     * @tparam T floating-point element type.
     * @tparam D device of the tensors.
     */
    template<class T, device::kind D = device::kind::cpu>
    requires properties::fractional_number<T>
    class gaussian_nb_classifier : public classifier_base<gaussian_nb_classifier<T, D>, T, D> {
        using base = classifier_base<gaussian_nb_classifier<T, D>, T, D>;
        friend base;

        public:
        explicit gaussian_nb_classifier(gaussian_nb_options options = {})
            : base("gaussian_nb_classifier"), options_(options) {
            if (!(options_.var_smoothing >= 0.0)) {
                log::raise<log::code::regressor_option>(
                    "gaussian_nb_classifier()", "var_smoothing", 0, options_.var_smoothing);
            }
        }

        /// Fits x (samples, features) to class indices y (samples) or (samples, 1).
        void fit(const tensor<T, D>& x, const tensor<T, D>& y) {
            const auto table = detail::read_labelled(x, y, "gaussian_nb_classifier::fit()");
            const auto& data = table.data;
            const std::size_t n = data.rows, d = data.features, k = table.classes;

            // Welford's update: one pass for the means and variances of every class and of all data.
            std::vector<double> count(k + 1, 0.0), mean((k + 1) * d, 0.0), spread((k + 1) * d, 0.0);
            for (std::size_t i = 0; i < n; ++i) {
                for (const std::size_t c : {table.labels[i], k}) {
                    count[c] += 1.0;
                    for (std::size_t j = 0; j < d; ++j) {
                        const double value = static_cast<double>(data.x[i * d + j]);
                        const double delta = value - mean[c * d + j];
                        mean[c * d + j] += delta / count[c];
                        spread[c * d + j] += delta * (value - mean[c * d + j]);
                    }
                }
            }

            double largest = 0.0;
            for (std::size_t j = 0; j < d; ++j) largest = std::max(largest, spread[k * d + j] / count[k]);
            // Keeps the variance above zero when every feature is constant.
            const double epsilon = std::max(options_.var_smoothing * largest, 1e-300);

            std::vector<double> variance(k * d), constant(k, -std::numeric_limits<double>::infinity());
            for (std::size_t c = 0; c < k; ++c) {
                if (count[c] == 0.0) continue;
                constant[c] = std::log(count[c] / static_cast<double>(n));
                for (std::size_t j = 0; j < d; ++j) {
                    variance[c * d + j] = spread[c * d + j] / count[c] + epsilon;
                    constant[c] -= 0.5 * std::log(2.0 * std::numbers::pi * variance[c * d + j]);
                }
            }
            mean.resize(k * d);
            mean_ = std::move(mean);
            variance_ = std::move(variance);
            constant_ = std::move(constant);
            this->set_fitted(d, k);
        }

        private:
        void probabilities(const regression::detail::table<T>& data, std::vector<T>& out) const {
            const std::size_t d = data.features, k = this->classes_;
            std::vector<double> scores(k);
            for (std::size_t i = 0; i < data.rows; ++i) {
                for (std::size_t c = 0; c < k; ++c) {
                    scores[c] = constant_[c];
                    if (std::isinf(scores[c])) continue;   // no sample of this class
                    for (std::size_t j = 0; j < d; ++j) {
                        const double diff = static_cast<double>(data.x[i * d + j]) - mean_[c * d + j];
                        scores[c] -= 0.5 * diff * diff / variance_[c * d + j];
                    }
                }
                detail::softmax(scores);
                for (std::size_t c = 0; c < k; ++c) out[i * k + c] = static_cast<T>(scores[c]);
            }
        }

        gaussian_nb_options options_;
        std::vector<double> mean_, variance_, constant_;
    };
}
