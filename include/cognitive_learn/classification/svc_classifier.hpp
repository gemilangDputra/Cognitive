#pragma once

/**
 * @file classification/svc_classifier.hpp
 * @brief Support vector classification, solved by SMO (common/smo.hpp).
 *
 *     svc_classifier<double> svc({.kernel = svm_kernel::rbf, .C = 10.0});
 *     svc.fit(x, y);                              // y: class indices, at least 2 classes
 *     auto labels = svc.predict(x_new);
 *     auto scores = svc.decision_function(x_new);
 *
 * Two classes train one machine; more classes train one against the rest (scikit-learn's `SVC`
 * uses one against one, so results can differ). The machines share the kernel rows, so memory can
 * reach samples^2 values. There is no `predict_proba`. `gamma = 0` means 1 / (features * variance of x).
 * Runs on the host: device tensors are copied there and back.
 */

#include <cstddef>
#include <utility>
#include <vector>

#include <cognitive_learn/common/labels.hpp>
#include <cognitive_learn/common/smo.hpp>

namespace cognitive::learn::classification {
    /// Hyperparameters of `svc_classifier`.
    struct svc_options {
        svm_kernel kernel = svm_kernel::rbf;
        /// Cost of errors, greater than 0.
        double C = 1.0;
        /// Kernel coefficient, 0 or greater.
        double gamma = 0.0;
        /// Degree of the polynomial kernel.
        unsigned degree = 3;
        double coef0 = 0.0;
        /// Largest violation of the optimality conditions that is accepted, greater than 0.
        double tol = 1e-3;
        /// Largest number of SMO steps of one machine.
        std::size_t max_iter = 1'000'000;
    };

    /**
     * @brief Support vector classifier.
     * @tparam T floating-point element type.
     * @tparam D device of the tensors.
     */
    template<class T, device::kind D = device::kind::cpu>
    requires properties::fractional_number<T>
    class svc_classifier {
        public:
        explicit svc_classifier(svc_options options = {}) : options_(options) {
            constexpr auto where = "svc_classifier()";
            if (!(options_.C > 0.0)) {
                log::raise<log::code::regressor_option_range>(where, "C", "greater than 0", options_.C);
            }
            if (!(options_.tol > 0.0)) {
                log::raise<log::code::regressor_option_range>(where, "tol", "greater than 0", options_.tol);
            }
            if (!(options_.gamma >= 0.0)) log::raise<log::code::regressor_option>(where, "gamma", 0, options_.gamma);
            if (options_.max_iter < 1) {
                log::raise<log::code::regressor_option>(where, "max_iter", 1, options_.max_iter);
            }
        }

        /// Fits x (samples, features) to class indices y (samples) or (samples, 1).
        void fit(const tensor<T, D>& x, const tensor<T, D>& y) {
            constexpr auto where = "svc_classifier::fit()";
            const auto table = detail::read_labelled(x, y, where);
            const auto& data = table.data;
            const std::size_t n = data.rows, d = data.features, classes = table.classes;
            if (classes < 2) log::raise<log::code::classifier_one_class>(where);
            const double gamma = options_.gamma > 0.0 ? options_.gamma
                                                      : cognitive::learn::svm::scale_gamma(data.x, d);
            cognitive::learn::svm::kernel_cache<T> cache(data.x, n, d, kernel(gamma));

            // Two classes: one machine, positive means class 1.
            const std::size_t machines = classes == 2 ? 1 : classes;
            std::vector<std::vector<double>> weights(machines);
            std::vector<double> offsets(machines);
            std::vector<char> used(n, 0);
            std::vector<double> sign(n);
            for (std::size_t m = 0; m < machines; ++m) {
                const std::size_t positive = classes == 2 ? 1 : m;
                for (std::size_t i = 0; i < n; ++i) sign[i] = table.labels[i] == positive ? 1.0 : -1.0;
                auto result = cognitive::learn::svm::solve_smo(
                    cache, std::vector<double>(n, -1.0), [&sign](std::size_t t) { return sign[t]; }, options_.C,
                    options_.tol, options_.max_iter);
                if (!result.converged) log::warn<log::code::regressor_no_convergence>(where, result.iterations);
                for (std::size_t i = 0; i < n; ++i) {
                    if (result.a[i] != 0.0) used[i] = 1;
                    result.a[i] *= sign[i];
                }
                weights[m] = std::move(result.a);
                offsets[m] = -result.rho;
            }

            // Keep each support vector once, whichever machines use it.
            std::vector<T> support;
            std::vector<std::vector<double>> packed(machines);
            for (std::size_t i = 0; i < n; ++i) {
                if (!used[i]) continue;
                support.insert(support.end(), data.x.begin() + i * d, data.x.begin() + (i + 1) * d);
                for (std::size_t m = 0; m < machines; ++m) packed[m].push_back(weights[m][i]);
            }
            support_ = std::move(support);
            weights_ = std::move(packed);
            offsets_ = std::move(offsets);
            gamma_ = gamma;
            features_ = d;
            classes_ = classes;
        }

        /// Signed scores, shape (samples) for two classes, else (samples, classes).
        tensor<T, D> decision_function(const tensor<T, D>& x) const {
            const auto [scores, rows] = evaluate(x, "svc_classifier::decision_function()");
            const std::vector<T> out(scores.begin(), scores.end());
            if (classes_ == 2) return tensor<T, D>::from_flat({rows}, out);
            return tensor<T, D>::from_flat({rows, classes_}, out);
        }

        /// Class index of each sample, shape (samples).
        tensor<T, D> predict(const tensor<T, D>& x) const {
            const auto [scores, rows] = evaluate(x, "svc_classifier::predict()");
            std::vector<T> out(rows);
            for (std::size_t i = 0; i < rows; ++i) {
                const std::size_t label = classes_ == 2 ? (scores[i] > 0.0 ? 1 : 0)
                                                        : detail::best_class(scores.data() + i * classes_, classes_);
                out[i] = static_cast<T>(label);
            }
            return tensor<T, D>::from_flat({rows}, out);
        }

        bool fitted() const { return classes_ != 0; }
        std::size_t class_count() const { return classes_; }
        /// Training samples used by at least one machine.
        std::size_t support_count() const { return features_ == 0 ? 0 : support_.size() / features_; }

        private:
        struct evaluation {
            std::vector<double> scores;
            std::size_t rows;
        };

        evaluation evaluate(const tensor<T, D>& x, const char* where) const {
            if (!fitted()) log::raise<log::code::regressor_not_fitted>(where);
            const auto data = regression::detail::read_query(x, features_, where);
            const std::size_t machines = weights_.size(), count = support_count();
            const auto k = kernel(gamma_);
            std::vector<double> scores(data.rows * machines);
            for (std::size_t q = 0; q < data.rows; ++q) {
                double* out = scores.data() + q * machines;
                for (std::size_t m = 0; m < machines; ++m) out[m] = offsets_[m];
                for (std::size_t s = 0; s < count; ++s) {
                    const double value = k(data.x.data() + q * features_, support_.data() + s * features_, features_);
                    for (std::size_t m = 0; m < machines; ++m) out[m] += weights_[m][s] * value;
                }
            }
            return {std::move(scores), data.rows};
        }

        cognitive::learn::svm::kernel_params kernel(double gamma) const {
            return {options_.kernel, gamma, options_.degree, options_.coef0};
        }

        svc_options options_;
        std::vector<T> support_;
        std::vector<std::vector<double>> weights_;
        std::vector<double> offsets_;
        double gamma_ = 0.0;
        std::size_t features_ = 0;
        std::size_t classes_ = 0;
    };
}
