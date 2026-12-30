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

#include <cstddef>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#include <cognitive_learn/common/cart.hpp>

namespace cognitive::learn::regression {
    using cognitive::learn::tree_splitter;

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
        /// Seed of the feature and threshold draws.
        unsigned seed = 42;
        tree_splitter splitter = tree_splitter::best;
    };

    namespace detail {
        inline cognitive::learn::detail::cart_options to_cart(const decision_tree_options& o) {
            return {o.max_depth, o.min_samples_split, o.min_samples_leaf, o.max_features, o.splitter};
        }
    }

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
            cognitive::learn::detail::check_cart_options(detail::to_cart(options_), "decision_tree_regressor()");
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
            cognitive::learn::detail::mse_criterion<T> criterion(data.y);
            tree_.grow(data, std::move(rows), criterion, detail::to_cart(options_), rng);
        }

        /**
         * @brief Predicts the targets.
         * @param x inputs of shape (samples, features).
         * @return predictions of shape (samples).
         */
        tensor<T, D> predict(const tensor<T, D>& x) const {
            constexpr auto where = "decision_tree_regressor::predict()";
            if (!fitted()) log::raise<log::code::regressor_not_fitted>(where);
            const auto data = detail::read_query(x, tree_.features(), where);
            std::vector<T> out(data.rows);
            for (std::size_t i = 0; i < data.rows; ++i) out[i] = *tree_.value_of(data.x.data() + i * data.features);
            return tensor<T, D>::from_flat({data.rows}, out);
        }

        /// True once `fit` has succeeded.
        bool fitted() const { return tree_.fitted(); }

        /// Number of nodes, splits and leaves together.
        std::size_t node_count() const { return tree_.node_count(); }

        private:
        decision_tree_options options_;
        cognitive::learn::detail::cart<T> tree_;
    };
}
