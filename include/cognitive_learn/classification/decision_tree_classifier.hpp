#pragma once

/**
 * @file classification/decision_tree_classifier.hpp
 * @brief CART classification tree with the Gini or entropy criterion.
 *
 *     decision_tree_classifier<double> tree({.max_depth = 4});
 *     tree.fit(x, y);                        // x: (samples, features), y: class indices 0, 1, 2, ...
 *     auto labels = tree.predict(x_new);     // (samples)
 *     auto proba = tree.predict_proba(x_new);   // (samples, classes)
 *
 * The number of classes is the largest label plus one. A sample goes left when
 * `x[feature] <= threshold`. A leaf holds the share of each class among its samples.
 * The tree is built and walked on the host: device tensors are copied there and back.
 */

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#include <cognitive_learn/classification/classifier_base.hpp>
#include <cognitive_learn/common/cart.hpp>

namespace cognitive::learn::classification {
    using cognitive::learn::split_criterion;
    using cognitive::learn::tree_splitter;

    /// Hyperparameters of `decision_tree_classifier`.
    struct decision_tree_options {
        split_criterion criterion = split_criterion::gini;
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
     * @brief Classification tree.
     * @tparam T floating-point element type.
     * @tparam D device of the tensors.
     */
    template<class T, device::kind D = device::kind::cpu>
    requires properties::fractional_number<T>
    class decision_tree_classifier : public classifier_base<decision_tree_classifier<T, D>, T, D> {
        using base = classifier_base<decision_tree_classifier<T, D>, T, D>;
        friend base;

        public:
        explicit decision_tree_classifier(decision_tree_options options = {})
            : base("decision_tree_classifier"), options_(options) {
            cognitive::learn::detail::check_cart_options(detail::to_cart(options_), "decision_tree_classifier()");
        }

        /// Fits x (samples, features) to class indices y (samples) or (samples, 1).
        void fit(const tensor<T, D>& x, const tensor<T, D>& y) {
            const auto table = detail::read_labelled(x, y, "decision_tree_classifier::fit()");
            std::vector<std::size_t> rows(table.data.rows);
            std::iota(rows.begin(), rows.end(), std::size_t{0});
            std::mt19937 rng(options_.seed);
            cognitive::learn::detail::class_criterion<T> criterion(table.labels, table.classes, options_.criterion);
            tree_.grow(table.data, std::move(rows), criterion, detail::to_cart(options_), rng);
            this->set_fitted(table.data.features, table.classes);
        }

        std::size_t node_count() const { return tree_.node_count(); }

        private:
        void probabilities(const regression::detail::table<T>& data, std::vector<T>& out) const {
            for (std::size_t i = 0; i < data.rows; ++i) {
                const T* shares = tree_.value_of(data.x.data() + i * data.features);
                std::copy(shares, shares + this->classes_, out.data() + i * this->classes_);
            }
        }

        decision_tree_options options_;
        cognitive::learn::detail::cart<T> tree_;
    };
}
