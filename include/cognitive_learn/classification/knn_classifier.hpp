#pragma once

/**
 * @file classification/knn_classifier.hpp
 * @brief k-nearest-neighbours classification with Euclidean distance.
 *
 *     knn_classifier<double> knn({.n_neighbors = 5});
 *     knn.fit(x, y);                        // only stores the data
 *     auto labels = knn.predict(x_new);
 *     auto proba = knn.predict_proba(x_new);
 *
 * The neighbours vote, with weight 1 or 1 / distance. Ties go to the lower class.
 * Features are not scaled, so scale them first if their ranges differ.
 */

#include <cstddef>
#include <utility>
#include <vector>

#include <cognitive_learn/classification/classifier_base.hpp>
#include <cognitive_learn/common/neighbors.hpp>

namespace cognitive::learn::classification {
    using cognitive::learn::knn_options;
    using cognitive::learn::knn_weights;

    /**
     * @brief k-nearest-neighbours classifier.
     * @tparam T floating-point element type.
     * @tparam D device of the tensors.
     */
    template<class T, device::kind D = device::kind::cpu>
    requires properties::fractional_number<T>
    class knn_classifier : public classifier_base<knn_classifier<T, D>, T, D> {
        using base = classifier_base<knn_classifier<T, D>, T, D>;
        friend base;

        public:
        explicit knn_classifier(knn_options options = {}) : base("knn_classifier"), options_(options) {
            cognitive::learn::detail::check_knn_options(options_, "knn_classifier()");
        }

        /// Stores x (samples, features) and the class indices y (samples) or (samples, 1).
        void fit(const tensor<T, D>& x, const tensor<T, D>& y) {
            auto table = detail::read_labelled(x, y, "knn_classifier::fit()");
            if (options_.n_neighbors > table.data.rows) {
                log::raise<log::code::regressor_neighbors>(
                    "knn_classifier::fit()", options_.n_neighbors, table.data.rows);
            }
            table_ = std::move(table);
            this->set_fitted(table_.data.features, table_.classes);
        }

        private:
        void probabilities(const regression::detail::table<T>& query, std::vector<T>& out) const {
            const std::size_t classes = this->classes_;
            cognitive::learn::detail::for_neighbors(
                table_.data, query, options_, [&](std::size_t q, std::size_t row, T weight) {
                    out[q * classes + table_.labels[row]] += weight;
                });
            for (std::size_t q = 0; q < query.rows; ++q) {
                T total = T{0};
                for (std::size_t c = 0; c < classes; ++c) total += out[q * classes + c];
                for (std::size_t c = 0; c < classes; ++c) out[q * classes + c] /= total;
            }
        }

        knn_options options_;
        detail::labelled_table<T> table_;
    };
}
