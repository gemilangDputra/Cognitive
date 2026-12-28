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
#include <cmath>
#include <cstddef>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#include <cognitive_learn/regression/tree_data.hpp>

namespace cognitive::learn::classification {
    /// Impurity measure of a node.
    enum class split_criterion { gini, entropy };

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
        /// Seed of the feature draw.
        unsigned seed = 42;
    };

    namespace detail {
        inline constexpr std::size_t max_classes = 1'000'000;

        /// Training data with the labels as indices.
        template<class T>
        struct labelled_table {
            regression::detail::table<T> data;
            std::vector<std::size_t> labels;
            std::size_t classes = 0;
        };

        template<class T, device::kind D>
        labelled_table<T> read_labelled(const tensor<T, D>& x, const tensor<T, D>& y, std::string_view where) {
            labelled_table<T> out;
            out.data = regression::detail::read_training(x, y, where);
            out.labels.reserve(out.data.rows);
            for (const T value : out.data.y) {
                if (value < T{0} || value != std::floor(value)) {
                    log::raise<log::code::class_index_value>(where, value);
                }
                if (value >= static_cast<T>(max_classes)) {
                    log::raise<log::code::class_index_range>(where, value, max_classes);
                }
                out.labels.push_back(static_cast<std::size_t>(value));
                out.classes = std::max(out.classes, out.labels.back() + 1);
            }
            return out;
        }

        /// Index of the largest share; ties go to the lower class.
        template<class T>
        std::size_t best_class(const T* proba, std::size_t classes) {
            return static_cast<std::size_t>(std::max_element(proba, proba + classes) - proba);
        }
    }

    template<class T, device::kind D>
    requires properties::fractional_number<T>
    class random_forest_classifier;

    /**
     * @brief Classification tree.
     * @tparam T floating-point element type.
     * @tparam D device of the tensors.
     */
    template<class T, device::kind D = device::kind::cpu>
    requires properties::fractional_number<T>
    class decision_tree_classifier {
        public:
        explicit decision_tree_classifier(decision_tree_options options = {}) : options_(options) {
            if (options_.min_samples_split < 2) {
                log::raise<log::code::regressor_option>(
                    "decision_tree_classifier()", "min_samples_split", 2, options_.min_samples_split);
            }
            if (options_.min_samples_leaf < 1) {
                log::raise<log::code::regressor_option>(
                    "decision_tree_classifier()", "min_samples_leaf", 1, options_.min_samples_leaf);
            }
        }

        /// Fits x (samples, features) to class indices y (samples) or (samples, 1).
        void fit(const tensor<T, D>& x, const tensor<T, D>& y) {
            const auto table = detail::read_labelled(x, y, "decision_tree_classifier::fit()");
            std::vector<std::size_t> rows(table.data.rows);
            std::iota(rows.begin(), rows.end(), std::size_t{0});
            std::mt19937 rng(options_.seed);
            grow(table, std::move(rows), rng);
        }

        /// Class index of each sample, shape (samples).
        tensor<T, D> predict(const tensor<T, D>& x) const {
            const auto data = read_query(x, "decision_tree_classifier::predict()");
            std::vector<T> out(data.rows);
            for (std::size_t i = 0; i < data.rows; ++i) {
                const T* proba = proba_of(data.x.data() + i * features_);
                out[i] = static_cast<T>(detail::best_class(proba, classes_));
            }
            return tensor<T, D>::from_flat({data.rows}, out);
        }

        /// Share of each class, shape (samples, classes).
        tensor<T, D> predict_proba(const tensor<T, D>& x) const {
            const auto data = read_query(x, "decision_tree_classifier::predict_proba()");
            std::vector<T> out;
            out.reserve(data.rows * classes_);
            for (std::size_t i = 0; i < data.rows; ++i) {
                const T* proba = proba_of(data.x.data() + i * features_);
                out.insert(out.end(), proba, proba + classes_);
            }
            return tensor<T, D>::from_flat({data.rows, classes_}, out);
        }

        bool fitted() const { return !nodes_.empty(); }
        std::size_t class_count() const { return classes_; }
        std::size_t node_count() const { return nodes_.size(); }

        private:
        friend class random_forest_classifier<T, D>;

        /// A split, or a leaf when `left` is 0. A leaf's shares start at `leaf` in `shares_`.
        struct node {
            std::size_t feature = 0;
            T threshold = T{0};
            std::size_t left = 0;
            std::size_t right = 0;
            std::size_t leaf = 0;
        };

        struct split {
            bool found = false;
            std::size_t feature = 0;
            T threshold = T{0};
            double score = 0.0;
        };

        regression::detail::table<T> read_query(const tensor<T, D>& x, std::string_view where) const {
            if (!fitted()) log::raise<log::code::regressor_not_fitted>(where);
            auto data = regression::detail::read_inputs(x, where);
            if (data.features != features_) {
                log::raise<log::code::regressor_features>(where, features_, data.features);
            }
            return data;
        }

        const T* proba_of(const T* row) const {
            std::size_t i = 0;
            while (nodes_[i].left != 0) {
                i = row[nodes_[i].feature] <= nodes_[i].threshold ? nodes_[i].left : nodes_[i].right;
            }
            return shares_.data() + nodes_[i].leaf;
        }

        void grow(const detail::labelled_table<T>& table, std::vector<std::size_t> rows, std::mt19937& rng) {
            struct task { std::size_t id, begin, end, depth; };

            const auto& data = table.data;
            std::vector<node> nodes(1);
            std::vector<T> shares;
            std::vector<task> stack{{0, 0, rows.size(), 0}};
            std::vector<std::size_t> counts(table.classes);

            while (!stack.empty()) {
                const task t = stack.back();
                stack.pop_back();
                const std::size_t count = t.end - t.begin;

                std::fill(counts.begin(), counts.end(), std::size_t{0});
                for (std::size_t i = t.begin; i < t.end; ++i) ++counts[table.labels[rows[i]]];
                const bool pure = std::find(counts.begin(), counts.end(), count) != counts.end();

                split best;
                if (!pure && count >= options_.min_samples_split &&
                    (options_.max_depth == 0 || t.depth < options_.max_depth)) {
                    best = best_split(table, rows, t.begin, t.end, counts, rng);
                }
                if (!best.found) {
                    nodes[t.id].leaf = shares.size();
                    for (const std::size_t c : counts) {
                        shares.push_back(static_cast<T>(c) / static_cast<T>(count));
                    }
                    continue;
                }

                const auto middle = std::partition(
                    rows.begin() + t.begin, rows.begin() + t.end, [&](std::size_t r) {
                        return data.x[r * data.features + best.feature] <= best.threshold;
                    });
                const std::size_t cut = static_cast<std::size_t>(middle - rows.begin());

                const std::size_t left = nodes.size();
                nodes.resize(left + 2);
                nodes[t.id] = node{best.feature, best.threshold, left, left + 1, 0};
                stack.push_back({left, t.begin, cut, t.depth + 1});
                stack.push_back({left + 1, cut, t.end, t.depth + 1});
            }
            nodes_ = std::move(nodes);
            shares_ = std::move(shares);
            features_ = data.features;
            classes_ = table.classes;
        }

        /// What one class adds to the score of a side holding `c` of its samples.
        double term(std::size_t c) const {
            const double value = static_cast<double>(c);
            if (options_.criterion == split_criterion::gini) return value * value;
            return c == 0 ? 0.0 : value * std::log(value);
        }

        split best_split(const detail::labelled_table<T>& table, const std::vector<std::size_t>& rows,
                         std::size_t begin, std::size_t end, const std::vector<std::size_t>& counts,
                         std::mt19937& rng) const {
            const auto& data = table.data;
            std::vector<std::size_t> features(data.features);
            std::iota(features.begin(), features.end(), std::size_t{0});
            const bool sample = options_.max_features != 0 && options_.max_features < data.features;
            if (sample) std::shuffle(features.begin(), features.end(), rng);

            const std::size_t count = end - begin;
            const bool gini = options_.criterion == split_criterion::gini;
            std::vector<std::pair<T, std::size_t>> column(count);   // (feature value, label)
            std::vector<std::size_t> left(counts.size()), right(counts.size());
            split best;
            std::size_t tried = 0;

            for (const std::size_t f : features) {
                if (sample && tried >= options_.max_features && best.found) break;
                ++tried;

                for (std::size_t i = 0; i < count; ++i) {
                    const std::size_t r = rows[begin + i];
                    column[i] = {data.x[r * data.features + f], table.labels[r]};
                }
                std::sort(column.begin(), column.end());

                std::fill(left.begin(), left.end(), std::size_t{0});
                right = counts;
                double left_terms = 0.0;
                double right_terms = 0.0;
                for (const std::size_t c : counts) right_terms += term(c);

                // Moving one sample changes only the term of its class.
                for (std::size_t i = 0; i + 1 < count; ++i) {
                    const std::size_t label = column[i].second;
                    left_terms -= term(left[label]);
                    right_terms -= term(right[label]);
                    left_terms += term(++left[label]);
                    right_terms += term(--right[label]);

                    const std::size_t n_left = i + 1;
                    const std::size_t n_right = count - n_left;
                    if (column[i].first == column[i + 1].first) continue;
                    if (n_left < options_.min_samples_leaf || n_right < options_.min_samples_leaf) continue;

                    // Higher is better for both criteria.
                    const double nl = static_cast<double>(n_left);
                    const double nr = static_cast<double>(n_right);
                    const double score = gini ? left_terms / nl + right_terms / nr
                                              : left_terms - nl * std::log(nl) + right_terms - nr * std::log(nr);
                    if (!best.found || score > best.score) {
                        T threshold = column[i].first / T{2} + column[i + 1].first / T{2};
                        if (!(threshold >= column[i].first && threshold < column[i + 1].first)) {
                            threshold = column[i].first;
                        }
                        best = split{true, f, threshold, score};
                    }
                }
            }
            return best;
        }

        decision_tree_options options_;
        std::vector<node> nodes_;
        std::vector<T> shares_;
        std::size_t features_ = 0;
        std::size_t classes_ = 0;
    };
}
