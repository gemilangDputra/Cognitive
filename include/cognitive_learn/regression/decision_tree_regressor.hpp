#pragma once

/**
 * @file regression/decision_tree_regressor.hpp
 * @brief CART regression tree with the squared-error criterion.
 *
 *     decision_tree_regressor<double> tree({.max_depth = 4});
 *     tree.fit(x, y);                        // x: (samples, features), y: (samples)
 *     auto y_pred = tree.predict(x_new);
 *
 * Each node picks the feature and threshold that reduce the sum of squared errors the most.
 * A sample goes left when `x[feature] <= threshold`. A leaf predicts the mean of its targets.
 * The tree is built and walked on the host: device tensors are copied there and back.
 */

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#include <cognitive_learn/regression/tree_data.hpp>

namespace cognitive::learn::regression {
    /// Hyperparameters of `decision_tree_regressor`.
    struct decision_tree_options {
        /// Largest number of splits from the root to a leaf. Zero means no limit.
        std::size_t max_depth = 0;
        /// A node with fewer samples becomes a leaf. At least 2.
        std::size_t min_samples_split = 2;
        /// Smallest number of samples on each side of a split. At least 1.
        std::size_t min_samples_leaf = 1;
        /// Features tried at each node, drawn at random. Zero means all of them.
        std::size_t max_features = 0;
        /// Seed of the feature draw, used when `max_features` is below the feature count.
        unsigned seed = 42;
    };

    template<class T, device::kind D>
    requires properties::fractional_number<T>
    class random_forest_regressor;

    /**
     * @brief Regression tree.
     * @tparam T floating-point element type.
     * @tparam D device of the tensors.
     */
    template<class T, device::kind D = device::kind::cpu>
    requires properties::fractional_number<T>
    class decision_tree_regressor {
        public:
        /**
         * @brief Creates an unfitted tree.
         * @param options stopping rules and feature sampling.
         */
        explicit decision_tree_regressor(decision_tree_options options = {}) : options_(options) {
            if (options_.min_samples_split < 2) {
                log::raise<log::code::regressor_option>(
                    "decision_tree_regressor()", "min_samples_split", 2, options_.min_samples_split);
            }
            if (options_.min_samples_leaf < 1) {
                log::raise<log::code::regressor_option>(
                    "decision_tree_regressor()", "min_samples_leaf", 1, options_.min_samples_leaf);
            }
        }

        /**
         * @brief Builds the tree, replacing any previous one.
         * @param x inputs of shape (samples, features).
         * @param y targets of shape (samples) or (samples, 1).
         */
        void fit(const tensor<T, D>& x, const tensor<T, D>& y) {
            const auto data = detail::read_training(x, y, "decision_tree_regressor::fit()");
            std::vector<std::size_t> rows(data.rows);
            std::iota(rows.begin(), rows.end(), std::size_t{0});
            std::mt19937 rng(options_.seed);
            grow(data, std::move(rows), rng);
        }

        /**
         * @brief Predicts the targets.
         * @param x inputs of shape (samples, features).
         * @return predictions of shape (samples).
         */
        tensor<T, D> predict(const tensor<T, D>& x) const {
            constexpr auto where = "decision_tree_regressor::predict()";
            if (!fitted()) log::raise<log::code::regressor_not_fitted>(where);
            const auto data = detail::read_inputs(x, where);
            if (data.features != features_) {
                log::raise<log::code::regressor_features>(where, features_, data.features);
            }
            std::vector<T> out(data.rows);
            for (std::size_t i = 0; i < data.rows; ++i) out[i] = value_of(data.x.data() + i * features_);
            return tensor<T, D>::from_flat({data.rows}, out);
        }

        /// True once `fit` has succeeded.
        bool fitted() const { return !nodes_.empty(); }

        /// Number of nodes, splits and leaves together.
        std::size_t node_count() const { return nodes_.size(); }

        private:
        friend class random_forest_regressor<T, D>;

        /// A split, or a leaf when `left` is 0 (the root is never a child).
        struct node {
            std::size_t feature = 0;
            T threshold = T{0};
            T value = T{0};
            std::size_t left = 0;
            std::size_t right = 0;
        };

        struct split {
            bool found = false;
            std::size_t feature = 0;
            T threshold = T{0};
            T gain = T{0};
        };

        T value_of(const T* row) const {
            std::size_t i = 0;
            while (nodes_[i].left != 0) {
                i = row[nodes_[i].feature] <= nodes_[i].threshold ? nodes_[i].left : nodes_[i].right;
            }
            return nodes_[i].value;
        }

        /// Builds from the given sample indices (repeats allowed), with a stack instead of recursion.
        void grow(const detail::table<T>& data, std::vector<std::size_t> rows, std::mt19937& rng) {
            struct task { std::size_t id, begin, end, depth; };

            std::vector<node> nodes(1);
            std::vector<task> stack{{0, 0, rows.size(), 0}};
            while (!stack.empty()) {
                const task t = stack.back();
                stack.pop_back();
                const std::size_t count = t.end - t.begin;

                T sum = T{0};
                bool constant = true;
                for (std::size_t i = t.begin; i < t.end; ++i) {
                    sum += data.y[rows[i]];
                    constant = constant && data.y[rows[i]] == data.y[rows[t.begin]];
                }
                const T mean = constant ? data.y[rows[t.begin]] : sum / static_cast<T>(count);
                nodes[t.id].value = mean;

                if (constant || count < options_.min_samples_split ||
                    (options_.max_depth != 0 && t.depth >= options_.max_depth)) continue;

                const split best = best_split(data, rows, t.begin, t.end, mean, rng);
                if (!best.found) continue;

                const auto middle = std::partition(
                    rows.begin() + t.begin, rows.begin() + t.end, [&](std::size_t r) {
                        return data.x[r * data.features + best.feature] <= best.threshold;
                    });
                const std::size_t cut = static_cast<std::size_t>(middle - rows.begin());

                const std::size_t left = nodes.size();
                nodes.resize(left + 2);
                nodes[t.id] = node{best.feature, best.threshold, mean, left, left + 1};
                stack.push_back({left, t.begin, cut, t.depth + 1});
                stack.push_back({left + 1, cut, t.end, t.depth + 1});
            }
            nodes_ = std::move(nodes);
            features_ = data.features;
        }

        split best_split(const detail::table<T>& data, const std::vector<std::size_t>& rows,
                         std::size_t begin, std::size_t end, T mean, std::mt19937& rng) const {
            std::vector<std::size_t> features(data.features);
            std::iota(features.begin(), features.end(), std::size_t{0});
            const bool sample = options_.max_features != 0 && options_.max_features < data.features;
            if (sample) std::shuffle(features.begin(), features.end(), rng);

            const std::size_t count = end - begin;
            std::vector<std::pair<T, T>> column(count);   // (feature value, centred target)
            split best;
            std::size_t tried = 0;

            for (const std::size_t f : features) {
                // Keep looking past `max_features` only while no valid split has turned up.
                if (sample && tried >= options_.max_features && best.found) break;
                ++tried;

                T total = T{0};
                for (std::size_t i = 0; i < count; ++i) {
                    const std::size_t r = rows[begin + i];
                    column[i] = {data.x[r * data.features + f], data.y[r] - mean};
                    total += column[i].second;
                }
                std::sort(column.begin(), column.end());

                T left_sum = T{0};
                for (std::size_t i = 0; i + 1 < count; ++i) {
                    left_sum += column[i].second;
                    const std::size_t n_left = i + 1;
                    const std::size_t n_right = count - n_left;
                    if (column[i].first == column[i + 1].first) continue;
                    if (n_left < options_.min_samples_leaf || n_right < options_.min_samples_leaf) continue;

                    const T right_sum = total - left_sum;
                    const T gain = left_sum * left_sum / static_cast<T>(n_left)
                                 + right_sum * right_sum / static_cast<T>(n_right)
                                 - total * total / static_cast<T>(count);
                    if (!best.found || gain > best.gain) {
                        T threshold = column[i].first / T{2} + column[i + 1].first / T{2};
                        if (!(threshold >= column[i].first && threshold < column[i + 1].first)) {
                            threshold = column[i].first;
                        }
                        best = split{true, f, threshold, gain};
                    }
                }
            }
            return best;
        }

        decision_tree_options options_;
        std::vector<node> nodes_;
        std::size_t features_ = 0;
    };
}
