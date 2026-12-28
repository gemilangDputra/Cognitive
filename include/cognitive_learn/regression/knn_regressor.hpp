#pragma once

/**
 * @file regression/knn_regressor.hpp
 * @brief k-nearest-neighbours regression with Euclidean distance.
 *
 *     knn_regressor<double> knn({.n_neighbors = 5});
 *     knn.fit(x, y);                        // only stores the data
 *     auto y_pred = knn.predict(x_new);
 *
 * The prediction is the mean target of the `n_neighbors` closest training samples.
 * With `distance` weights each neighbour counts 1 / distance, and exact matches take over.
 * Brute-force search on the host. Features are not scaled, so scale them first if their ranges differ.
 */

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include <cognitive_learn/regression/tree_data.hpp>

namespace cognitive::learn::regression {
    /// How neighbours are weighted.
    enum class knn_weights { uniform, distance };

    /// Hyperparameters of `knn_regressor`.
    struct knn_options {
        /// Number of neighbours, from 1 to the number of training samples.
        std::size_t n_neighbors = 5;
        knn_weights weights = knn_weights::uniform;
    };

    /**
     * @brief k-nearest-neighbours regressor.
     * @tparam T floating-point element type.
     * @tparam D device of the tensors.
     */
    template<class T, device::kind D = device::kind::cpu>
    requires properties::fractional_number<T>
    class knn_regressor {
        public:
        explicit knn_regressor(knn_options options = {}) : options_(options) {
            if (options_.n_neighbors < 1) {
                log::raise<log::code::regressor_option>(
                    "knn_regressor()", "n_neighbors", 1, options_.n_neighbors);
            }
        }

        /// Stores x (samples, features) and y (samples) or (samples, 1).
        void fit(const tensor<T, D>& x, const tensor<T, D>& y) {
            auto data = detail::read_training(x, y, "knn_regressor::fit()");
            if (options_.n_neighbors > data.rows) {
                log::raise<log::code::regressor_neighbors>(
                    "knn_regressor::fit()", options_.n_neighbors, data.rows);
            }
            data_ = std::move(data);
        }

        /// Predictions of shape (samples).
        tensor<T, D> predict(const tensor<T, D>& x) const {
            constexpr auto where = "knn_regressor::predict()";
            if (!fitted()) log::raise<log::code::regressor_not_fitted>(where);
            const auto query = detail::read_inputs(x, where);
            const std::size_t d = data_.features;
            if (query.features != d) log::raise<log::code::regressor_features>(where, d, query.features);

            const std::size_t k = options_.n_neighbors;
            std::vector<std::pair<T, std::size_t>> near_rows(data_.rows);   // (squared distance, row)
            std::vector<T> out(query.rows);
            for (std::size_t q = 0; q < query.rows; ++q) {
                for (std::size_t r = 0; r < data_.rows; ++r) {
                    T sum = T{0};
                    for (std::size_t j = 0; j < d; ++j) {
                        const T diff = query.x[q * d + j] - data_.x[r * d + j];
                        sum += diff * diff;
                    }
                    near_rows[r] = {sum, r};
                }
                // Ties go to the earlier training row.
                std::partial_sort(near_rows.begin(), near_rows.begin() + k, near_rows.end());

                const bool exact = options_.weights == knn_weights::distance && near_rows[0].first == T{0};
                T total = T{0};
                T weight_sum = T{0};
                for (std::size_t i = 0; i < k; ++i) {
                    const auto [squared, row] = near_rows[i];
                    T weight = T{1};
                    if (exact) weight = squared == T{0} ? T{1} : T{0};
                    else if (options_.weights == knn_weights::distance) weight = T{1} / std::sqrt(squared);
                    total += weight * data_.y[row];
                    weight_sum += weight;
                }
                out[q] = total / weight_sum;
            }
            return tensor<T, D>::from_flat({query.rows}, out);
        }

        bool fitted() const { return data_.rows != 0; }

        private:
        knn_options options_;
        detail::table<T> data_;
    };
}
