#pragma once

/**
 * @file common/boosting.hpp
 * @brief Gradient boosting shared by the regressor and the classifier.
 *
 * Every round fits one tree per output to the negative gradient of the loss, then adds
 * `learning_rate` times that tree to the raw scores.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <random>
#include <string_view>
#include <utility>
#include <vector>

#include <cognitive_learn/common/cart.hpp>

namespace cognitive::learn {
    /// Hyperparameters of the gradient boosting models.
    struct gradient_boosting_options {
        /// Number of boosting rounds, at least 1.
        std::size_t n_estimators = 100;
        /// Shrinkage of every tree, greater than 0.
        double learning_rate = 0.1;
        /// Depth of every tree. Zero means no limit.
        std::size_t max_depth = 3;
        std::size_t min_samples_split = 2;
        std::size_t min_samples_leaf = 1;
        /// Features tried at each node. Zero means all of them.
        std::size_t max_features = 0;
        /// Share of the samples drawn without replacement for each round, in (0, 1].
        double subsample = 1.0;
        unsigned seed = 42;
    };
}

namespace cognitive::learn::detail {
    template<class T>
    class booster {
        public:
        booster(gradient_boosting_options options, std::string_view where) : options_(options) {
            if (options_.n_estimators < 1) {
                log::raise<log::code::regressor_option>(where, "n_estimators", 1, options_.n_estimators);
            }
            if (!(options_.learning_rate > 0.0)) {
                log::raise<log::code::learning_rate_invalid>(where, options_.learning_rate);
            }
            if (!(options_.subsample > 0.0 && options_.subsample <= 1.0)) {
                log::raise<log::code::regressor_option_range>(where, "subsample", "in (0, 1]", options_.subsample);
            }
            check_cart_options(tree_options(), where);
        }

        /**
         * @brief Trains the ensemble.
         * @param data inputs; `y` is not used.
         * @param initial raw score of each output before the first round.
         * @param residuals `(scores, out)`, both (rows * outputs): the negative gradient.
         * @param newton_factor zero keeps the mean of the residuals in each leaf (squared error).
         * Otherwise a leaf is factor * sum(r) / sum(|r| (1 - |r|)), the Newton step of the log loss.
         */
        template<class Residuals>
        void fit(const table<T>& data, std::vector<T> initial, Residuals residuals, double newton_factor) {
            const std::size_t n = data.rows;
            const std::size_t k = initial.size();
            std::vector<T> scores(n * k);
            for (std::size_t i = 0; i < n; ++i) std::copy(initial.begin(), initial.end(), scores.begin() + i * k);

            std::vector<cart<T>> trees;
            trees.reserve(options_.n_estimators * k);
            std::vector<T> gradient(n * k), target(n);
            std::vector<std::size_t> order(n);
            std::iota(order.begin(), order.end(), std::size_t{0});
            const std::size_t used = std::max<std::size_t>(
                1, static_cast<std::size_t>(options_.subsample * static_cast<double>(n)));
            std::mt19937 rng(options_.seed);
            const cart_options tree = tree_options();

            for (std::size_t round = 0; round < options_.n_estimators; ++round) {
                residuals(scores, gradient);
                if (used < n) std::shuffle(order.begin(), order.end(), rng);

                for (std::size_t c = 0; c < k; ++c) {
                    for (std::size_t i = 0; i < n; ++i) target[i] = gradient[i * k + c];
                    std::vector<std::size_t> rows(order.begin(), order.begin() + used);
                    mse_criterion<T> criterion(target);
                    cart<T>& grown = trees.emplace_back();
                    grown.grow(data, std::move(rows), criterion, tree, rng);
                    if (newton_factor != 0.0) {
                        newton_leaves(grown, data, target, {order.data(), used}, newton_factor);
                    }
                    for (std::size_t i = 0; i < n; ++i) {
                        scores[i * k + c] += static_cast<T>(options_.learning_rate)
                                           * *grown.value_of(data.x.data() + i * data.features);
                    }
                }
            }
            trees_ = std::move(trees);
            initial_ = std::move(initial);
            features_ = data.features;
        }

        /// Writes the raw score of each output for one sample.
        void scores(const T* row, double* out) const {
            const std::size_t k = initial_.size();
            for (std::size_t c = 0; c < k; ++c) out[c] = static_cast<double>(initial_[c]);
            for (std::size_t t = 0; t < trees_.size(); ++t) {
                out[t % k] += options_.learning_rate * static_cast<double>(*trees_[t].value_of(row));
            }
        }

        bool fitted() const { return !trees_.empty(); }
        std::size_t features() const { return features_; }

        private:
        cart_options tree_options() const {
            return {options_.max_depth, options_.min_samples_split, options_.min_samples_leaf,
                    options_.max_features, tree_splitter::best};
        }

        static void newton_leaves(cart<T>& tree, const table<T>& data, const std::vector<T>& residual,
                                  std::span<const std::size_t> rows, double factor) {
            std::vector<double> top(tree.values().size(), 0.0), bottom(tree.values().size(), 0.0);
            for (const std::size_t r : rows) {
                const std::size_t leaf = tree.leaf_of(data.x.data() + r * data.features);
                const double value = static_cast<double>(residual[r]);
                top[leaf] += value;
                bottom[leaf] += std::abs(value) * (1.0 - std::abs(value));
            }
            for (std::size_t leaf = 0; leaf < top.size(); ++leaf) {
                tree.values()[leaf] = bottom[leaf] > 1e-150
                    ? static_cast<T>(factor * top[leaf] / bottom[leaf]) : T{0};
            }
        }

        gradient_boosting_options options_;
        std::vector<cart<T>> trees_;
        std::vector<T> initial_;
        std::size_t features_ = 0;
    };
}
