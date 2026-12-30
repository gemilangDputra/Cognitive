#pragma once

/**
 * @file common/cart.hpp
 * @brief The binary tree behind every tree model: decision trees, forests, extra trees and boosting.
 *
 * `cart` grows and walks the tree. A criterion tells it what a leaf holds and how good a split is:
 * `mse_criterion` for regression, `class_criterion` for classification.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <random>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include <cognitive_learn/regression/tree_data.hpp>

namespace cognitive::learn {
    /// How the threshold of a feature is chosen.
    enum class tree_splitter {
        best,     ///< Every midpoint between two values is scored.
        random    ///< One uniform draw between the smallest and largest value (extra trees).
    };

    /// Impurity measure of a classification node.
    enum class split_criterion { gini, entropy };
}

namespace cognitive::learn::detail {
    using regression::detail::table;

    /// Stopping rules and sampling of one tree.
    struct cart_options {
        std::size_t max_depth = 0;
        std::size_t min_samples_split = 2;
        std::size_t min_samples_leaf = 1;
        std::size_t max_features = 0;
        tree_splitter splitter = tree_splitter::best;
    };

    inline void check_cart_options(const cart_options& options, std::string_view where) {
        if (options.min_samples_split < 2) {
            log::raise<log::code::regressor_option>(where, "min_samples_split", 2, options.min_samples_split);
        }
        if (options.min_samples_leaf < 1) {
            log::raise<log::code::regressor_option>(where, "min_samples_leaf", 1, options.min_samples_leaf);
        }
    }

    /// Squared error. A leaf holds the mean target.
    template<class T>
    class mse_criterion {
        public:
        explicit mse_criterion(const std::vector<T>& y) : y_(y.data()) {}

        static constexpr std::size_t outputs() { return 1; }

        /// Writes the leaf value and returns true when all targets are equal.
        bool begin_node(std::span<const std::size_t> rows, T* leaf) {
            T sum = T{0};
            bool constant = true;
            for (const std::size_t r : rows) {
                sum += y_[r];
                constant = constant && y_[r] == y_[rows[0]];
            }
            mean_ = constant ? y_[rows[0]] : sum / static_cast<T>(rows.size());
            total_ = T{0};
            for (const std::size_t r : rows) total_ += y_[r] - mean_;
            *leaf = mean_;
            return constant;
        }

        void begin_split() { left_ = T{0}; }
        void move_left(std::size_t row) { left_ += y_[row] - mean_; }

        /// Higher is better.
        T score(std::size_t n_left, std::size_t n_right) const {
            const T right = total_ - left_;
            return left_ * left_ / static_cast<T>(n_left) + right * right / static_cast<T>(n_right);
        }

        private:
        const T* y_;
        T mean_ = T{0};
        T total_ = T{0};
        T left_ = T{0};
    };

    /// Gini or entropy. A leaf holds the share of each class.
    template<class T>
    class class_criterion {
        public:
        class_criterion(const std::vector<std::size_t>& labels, std::size_t classes, split_criterion kind)
            : labels_(labels.data()), gini_(kind == split_criterion::gini),
              counts_(classes), left_(classes), right_(classes) {}

        std::size_t outputs() const { return counts_.size(); }

        bool begin_node(std::span<const std::size_t> rows, T* leaf) {
            std::fill(counts_.begin(), counts_.end(), std::size_t{0});
            for (const std::size_t r : rows) ++counts_[labels_[r]];
            bool pure = false;
            parent_terms_ = 0.0;
            for (std::size_t c = 0; c < counts_.size(); ++c) {
                leaf[c] = static_cast<T>(counts_[c]) / static_cast<T>(rows.size());
                pure = pure || counts_[c] == rows.size();
                parent_terms_ += term(counts_[c]);
            }
            return pure;
        }

        void begin_split() {
            std::fill(left_.begin(), left_.end(), std::size_t{0});
            right_ = counts_;
            left_terms_ = 0.0;
            right_terms_ = parent_terms_;
        }

        /// Moving one sample changes only the term of its class.
        void move_left(std::size_t row) {
            const std::size_t label = labels_[row];
            left_terms_ -= term(left_[label]);
            right_terms_ -= term(right_[label]);
            left_terms_ += term(++left_[label]);
            right_terms_ += term(--right_[label]);
        }

        double score(std::size_t n_left, std::size_t n_right) const {
            const double nl = static_cast<double>(n_left);
            const double nr = static_cast<double>(n_right);
            if (gini_) return left_terms_ / nl + right_terms_ / nr;
            return left_terms_ - nl * std::log(nl) + right_terms_ - nr * std::log(nr);
        }

        private:
        double term(std::size_t c) const {
            const double value = static_cast<double>(c);
            if (gini_) return value * value;
            return c == 0 ? 0.0 : value * std::log(value);
        }

        const std::size_t* labels_;
        bool gini_;
        std::vector<std::size_t> counts_, left_, right_;
        double parent_terms_ = 0.0;
        double left_terms_ = 0.0;
        double right_terms_ = 0.0;
    };

    /// The fitted tree. A sample goes left when `x[feature] <= threshold`.
    template<class T>
    class cart {
        public:
        /// Builds from the given sample indices (repeats allowed), with a stack instead of recursion.
        template<class Criterion>
        void grow(const table<T>& data, std::vector<std::size_t> rows, Criterion& criterion,
                  const cart_options& options, std::mt19937& rng) {
            struct task { std::size_t id, begin, end, depth; };

            const std::size_t width = criterion.outputs();
            std::vector<node> nodes(1);
            std::vector<T> values;
            std::vector<T> leaf(width);
            std::vector<task> stack{{0, 0, rows.size(), 0}};
            scratch buffers;
            buffers.column.reserve(rows.size());

            while (!stack.empty()) {
                const task t = stack.back();
                stack.pop_back();
                const std::span<const std::size_t> here(rows.data() + t.begin, t.end - t.begin);
                const bool pure = criterion.begin_node(here, leaf.data());

                split best;
                if (!pure && here.size() >= options.min_samples_split &&
                    (options.max_depth == 0 || t.depth < options.max_depth)) {
                    best = best_split(data, here, criterion, options, rng, buffers);
                }
                if (!best.found) {
                    nodes[t.id].value = values.size();
                    values.insert(values.end(), leaf.begin(), leaf.end());
                    continue;
                }

                const auto middle = std::partition(
                    rows.begin() + t.begin, rows.begin() + t.end, [&](std::size_t r) {
                        return data.x[r * data.features + best.feature] <= best.threshold;
                    });
                const std::size_t cut = static_cast<std::size_t>(middle - rows.begin());

                const std::size_t left = nodes.size();
                nodes.resize(left + 2);
                nodes[t.id] = node{best.feature, best.threshold, left, 0};
                stack.push_back({left, t.begin, cut, t.depth + 1});
                stack.push_back({left + 1, cut, t.end, t.depth + 1});
            }
            nodes_ = std::move(nodes);
            values_ = std::move(values);
            features_ = data.features;
        }

        /// Position in `values()` of the leaf that `row` falls into.
        std::size_t leaf_of(const T* row) const {
            std::size_t i = 0;
            while (nodes_[i].left != 0) {
                i = nodes_[i].left + (row[nodes_[i].feature] <= nodes_[i].threshold ? 0 : 1);
            }
            return nodes_[i].value;
        }

        const T* value_of(const T* row) const { return values_.data() + leaf_of(row); }

        /// Leaf values; boosting rewrites them after the tree is grown.
        std::vector<T>& values() { return values_; }

        bool fitted() const { return !nodes_.empty(); }
        std::size_t node_count() const { return nodes_.size(); }
        std::size_t features() const { return features_; }

        private:
        /// A split with children `left` and `left + 1`, or a leaf when `left` is 0.
        struct node {
            std::size_t feature = 0;
            T threshold = T{0};
            std::size_t left = 0;
            std::size_t value = 0;
        };

        struct split {
            bool found = false;
            std::size_t feature = 0;
            T threshold = T{0};
            double score = 0.0;
        };

        /// Buffers reused by every node of one tree.
        struct scratch {
            std::vector<std::size_t> features;
            std::vector<std::pair<T, std::size_t>> column;   // (feature value, row)
        };

        template<class Criterion>
        static split best_split(const table<T>& data, std::span<const std::size_t> rows, Criterion& criterion,
                                const cart_options& options, std::mt19937& rng, scratch& buffers) {
            buffers.features.resize(data.features);
            std::iota(buffers.features.begin(), buffers.features.end(), std::size_t{0});
            const bool sample = options.max_features != 0 && options.max_features < data.features;
            if (sample) std::shuffle(buffers.features.begin(), buffers.features.end(), rng);

            const std::size_t count = rows.size();
            const auto at = [&](std::size_t r, std::size_t f) { return data.x[r * data.features + f]; };
            split best;
            std::size_t tried = 0;

            const auto consider = [&](std::size_t f, T threshold, std::size_t n_left) {
                const std::size_t n_right = count - n_left;
                if (n_left < options.min_samples_leaf || n_right < options.min_samples_leaf) return;
                const double score = static_cast<double>(criterion.score(n_left, n_right));
                if (!best.found || score > best.score) best = split{true, f, threshold, score};
            };

            for (const std::size_t f : buffers.features) {
                // Keep looking past `max_features` only while no valid split has turned up.
                if (sample && tried >= options.max_features && best.found) break;
                ++tried;
                criterion.begin_split();

                if (options.splitter == tree_splitter::random) {
                    // One threshold per feature: two passes, no sorting.
                    T low = at(rows[0], f), high = low;
                    for (const std::size_t r : rows) {
                        low = std::min(low, at(r, f));
                        high = std::max(high, at(r, f));
                    }
                    if (!(low < high)) continue;
                    const T u = std::uniform_real_distribution<T>(T{0}, T{1})(rng);
                    T threshold = low * (T{1} - u) + high * u;
                    if (!(threshold >= low && threshold < high)) threshold = low;

                    std::size_t n_left = 0;
                    for (const std::size_t r : rows) {
                        if (at(r, f) <= threshold) {
                            criterion.move_left(r);
                            ++n_left;
                        }
                    }
                    consider(f, threshold, n_left);
                    continue;
                }

                auto& column = buffers.column;
                column.clear();
                for (const std::size_t r : rows) column.emplace_back(at(r, f), r);
                std::sort(column.begin(), column.end());

                for (std::size_t i = 0; i + 1 < count; ++i) {
                    criterion.move_left(column[i].second);
                    const T low = column[i].first, high = column[i + 1].first;
                    if (low == high) continue;
                    T threshold = low / T{2} + high / T{2};
                    if (!(threshold >= low && threshold < high)) threshold = low;
                    consider(f, threshold, i + 1);
                }
            }
            return best;
        }

        std::vector<node> nodes_;
        std::vector<T> values_;
        std::size_t features_ = 0;
    };
}
