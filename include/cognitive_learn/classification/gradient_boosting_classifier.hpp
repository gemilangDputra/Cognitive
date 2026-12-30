#pragma once

/**
 * @file classification/gradient_boosting_classifier.hpp
 * @brief Gradient boosting with the log loss.
 *
 *     gradient_boosting_classifier<double> model({.n_estimators = 100});
 *     model.fit(x, y);                       // y: class indices, at least 2 classes
 *     auto labels = model.predict(x_new);
 *     auto proba = model.predict_proba(x_new);
 *
 * Two classes use one tree per round (binomial deviance); more classes use one tree per class.
 * Leaves hold one Newton step. Runs on the host: device tensors are copied there and back.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include <cognitive_learn/classification/classifier_base.hpp>
#include <cognitive_learn/common/boosting.hpp>

namespace cognitive::learn::classification {
    using cognitive::learn::gradient_boosting_options;

    /**
     * @brief Gradient boosting classifier.
     * @tparam T floating-point element type.
     * @tparam D device of the tensors.
     */
    template<class T, device::kind D = device::kind::cpu>
    requires properties::fractional_number<T>
    class gradient_boosting_classifier : public classifier_base<gradient_boosting_classifier<T, D>, T, D> {
        using base = classifier_base<gradient_boosting_classifier<T, D>, T, D>;
        friend base;

        public:
        explicit gradient_boosting_classifier(gradient_boosting_options options = {})
            : base("gradient_boosting_classifier"), booster_(options, "gradient_boosting_classifier()") {}

        /// Fits x (samples, features) to class indices y (samples) or (samples, 1).
        void fit(const tensor<T, D>& x, const tensor<T, D>& y) {
            constexpr auto where = "gradient_boosting_classifier::fit()";
            const auto table = detail::read_labelled(x, y, where);
            const std::size_t n = table.data.rows;
            const std::size_t classes = table.classes;
            if (classes < 2) log::raise<log::code::classifier_one_class>(where);

            std::vector<double> prior(classes, 0.0);
            for (const std::size_t label : table.labels) prior[label] += 1.0 / static_cast<double>(n);
            const std::size_t outputs = classes == 2 ? 1 : classes;
            std::vector<T> initial(outputs);
            if (classes == 2) {
                const double p = std::clamp(prior[1], 1e-7, 1.0 - 1e-7);
                initial[0] = static_cast<T>(std::log(p / (1.0 - p)));
            } else {
                for (std::size_t c = 0; c < classes; ++c) {
                    initial[c] = static_cast<T>(std::log(std::max(prior[c], 1e-7)));
                }
            }

            std::vector<double> proba(outputs);
            booster_.fit(table.data, std::move(initial), [&](const std::vector<T>& scores, std::vector<T>& out) {
                for (std::size_t i = 0; i < n; ++i) {
                    for (std::size_t c = 0; c < outputs; ++c) proba[c] = static_cast<double>(scores[i * outputs + c]);
                    if (outputs == 1) {
                        out[i] = static_cast<T>((table.labels[i] == 1) - detail::sigmoid(proba[0]));
                        continue;
                    }
                    detail::softmax(proba);
                    for (std::size_t c = 0; c < outputs; ++c) {
                        out[i * outputs + c] = static_cast<T>((table.labels[i] == c) - proba[c]);
                    }
                }
            }, classes == 2 ? 1.0 : static_cast<double>(classes - 1) / static_cast<double>(classes));
            this->set_fitted(table.data.features, classes);
        }

        private:
        void probabilities(const regression::detail::table<T>& data, std::vector<T>& out) const {
            const std::size_t classes = this->classes_;
            std::vector<double> scores(classes);
            for (std::size_t i = 0; i < data.rows; ++i) {
                booster_.scores(data.x.data() + i * data.features, scores.data());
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

        cognitive::learn::detail::booster<T> booster_;
    };
}
