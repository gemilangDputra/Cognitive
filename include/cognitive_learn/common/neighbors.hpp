#pragma once

/**
 * @file common/neighbors.hpp
 * @brief Brute-force nearest neighbours shared by the KNN regressor and classifier.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

#include <cognitive_learn/common/parallel.hpp>
#include <cognitive_learn/regression/tree_data.hpp>

namespace cognitive::learn {
    /// How neighbours are weighted.
    enum class knn_weights { uniform, distance };

    /// Hyperparameters of the nearest-neighbour models.
    struct knn_options {
        /// Number of neighbours, from 1 to the number of training samples.
        std::size_t n_neighbors = 5;
        knn_weights weights = knn_weights::uniform;
        /// Threads used by `predict` on large inputs. Zero means one per hardware thread.
        std::size_t n_jobs = 0;
    };
}

namespace cognitive::learn::detail {
    /**
     * @brief Calls `visit(q, row, weight)` for the k closest training rows of every query q.
     * Calls for different q may run at the same time.
     */
    template<class T, class Visit>
    void for_neighbors(const regression::detail::table<T>& train, const regression::detail::table<T>& query,
                       const knn_options& options, Visit visit) {
        const std::size_t d = train.features;
        const std::size_t k = options.n_neighbors;
        // Threads cost more than they save on small inputs.
        const bool small = train.rows * query.rows * d < (std::size_t{1} << 18);

        parallel_for(query.rows, small ? 1 : options.n_jobs, [&] {
            // (squared distance, row), one buffer per thread
            return [&, near_rows = std::vector<std::pair<T, std::size_t>>(train.rows)](std::size_t q) mutable {
                const T* point = query.x.data() + q * d;
                for (std::size_t r = 0; r < train.rows; ++r) {
                    const T* other = train.x.data() + r * d;
                    T sum = T{0};
                    for (std::size_t j = 0; j < d; ++j) {
                        const T diff = point[j] - other[j];
                        sum += diff * diff;
                    }
                    near_rows[r] = {sum, r};
                }
                // Ties go to the earlier training row.
                std::partial_sort(near_rows.begin(), near_rows.begin() + k, near_rows.end());

                // With distance weights, exact matches take over.
                const bool by_distance = options.weights == knn_weights::distance;
                const bool exact = by_distance && near_rows[0].first == T{0};
                for (std::size_t i = 0; i < k; ++i) {
                    const auto [squared, row] = near_rows[i];
                    T weight = T{1};
                    if (exact) weight = squared == T{0} ? T{1} : T{0};
                    else if (by_distance) weight = T{1} / std::sqrt(squared);
                    visit(q, row, weight);
                }
            };
        });
    }

    inline void check_knn_options(const knn_options& options, std::string_view where) {
        if (options.n_neighbors < 1) {
            log::raise<log::code::regressor_option>(where, "n_neighbors", 1, options.n_neighbors);
        }
    }
}
