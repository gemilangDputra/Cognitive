#pragma once

/**
 * @file regression/gradient_boosting_regressor.hpp
 * @brief Gradient boosting with the squared-error loss.
 *
 *     gradient_boosting_regressor<double> model({.n_estimators = 200, .learning_rate = 0.05});
 *     model.fit(x, y);
 *     auto y_pred = model.predict(x_new);
 *
 * Starts from the mean target; every shallow tree is fitted to the current errors.
 * Runs on the host: device tensors are copied there and back.
 */

#include <cstddef>
#include <vector>

#include <cognitive_learn/common/boosting.hpp>

namespace cognitive::learn::regression {
    using cognitive::learn::gradient_boosting_options;

    /**
     * @brief Gradient boosting regressor.
     * @tparam T floating-point element type.
     * @tparam D device of the tensors.
     */
    template<class T, device::kind D = device::kind::cpu>
    requires properties::fractional_number<T>
    class gradient_boosting_regressor {
        public:
        explicit gradient_boosting_regressor(gradient_boosting_options options = {})
            : booster_(options, "gradient_boosting_regressor()") {}

        /// Fits x (samples, features) to y (samples) or (samples, 1).
        void fit(const tensor<T, D>& x, const tensor<T, D>& y) {
            const auto data = detail::read_training(x, y, "gradient_boosting_regressor::fit()");
            T mean = T{0};
            for (const T value : data.y) mean += value / static_cast<T>(data.rows);
            booster_.fit(data, {mean}, [&](const std::vector<T>& scores, std::vector<T>& out) {
                for (std::size_t i = 0; i < data.rows; ++i) out[i] = data.y[i] - scores[i];
            }, 0.0);
        }

        /// Predictions of shape (samples).
        tensor<T, D> predict(const tensor<T, D>& x) const {
            constexpr auto where = "gradient_boosting_regressor::predict()";
            if (!fitted()) log::raise<log::code::regressor_not_fitted>(where);
            const auto data = detail::read_query(x, booster_.features(), where);
            std::vector<T> out(data.rows);
            for (std::size_t i = 0; i < data.rows; ++i) {
                double score = 0.0;
                booster_.scores(data.x.data() + i * data.features, &score);
                out[i] = static_cast<T>(score);
            }
            return tensor<T, D>::from_flat({data.rows}, out);
        }

        bool fitted() const { return booster_.fitted(); }

        private:
        cognitive::learn::detail::booster<T> booster_;
    };
}
