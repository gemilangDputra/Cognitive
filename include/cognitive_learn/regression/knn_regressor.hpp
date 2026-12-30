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

#include <utility>
#include <vector>

#include <cognitive_learn/common/neighbors.hpp>

namespace cognitive::learn::regression {
    using cognitive::learn::knn_options;
    using cognitive::learn::knn_weights;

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
            cognitive::learn::detail::check_knn_options(options_, "knn_regressor()");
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
            const auto query = detail::read_query(x, data_.features, where);

            std::vector<T> out(query.rows, T{0}), weights(query.rows, T{0});
            cognitive::learn::detail::for_neighbors(
                data_, query, options_, [&](std::size_t q, std::size_t row, T weight) {
                    out[q] += weight * data_.y[row];
                    weights[q] += weight;
                });
            for (std::size_t q = 0; q < query.rows; ++q) out[q] /= weights[q];
            return tensor<T, D>::from_flat({query.rows}, out);
        }

        bool fitted() const { return data_.rows != 0; }

        private:
        knn_options options_;
        detail::table<T> data_;
    };
}
