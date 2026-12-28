#pragma once

/**
 * @file classification/random_forest_classifier.hpp
 * @brief Random forest classifier: the averaged class shares of many trees.
 *
 *     random_forest_classifier<double> forest({.n_trees = 100});
 *     forest.fit(x, y);
 *     auto labels = forest.predict(x_new);
 *     auto proba = forest.predict_proba(x_new);
 *
 * Every tree is trained on a bootstrap sample. `tree.max_features = 0` means the square root
 * of the feature count here. Trees are trained in parallel (`n_jobs`), each with its own seed
 * drawn from `seed`, so the result does not depend on `n_jobs`. `tree.seed` is not used.
 */

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <mutex>
#include <numeric>
#include <random>
#include <thread>
#include <utility>
#include <vector>

#include <cognitive_learn/classification/decision_tree_classifier.hpp>

namespace cognitive::learn::classification {
    /// Hyperparameters of `random_forest_classifier`.
    struct random_forest_options {
        std::size_t n_trees = 100;
        bool bootstrap = true;
        unsigned seed = 42;
        decision_tree_options tree = {};
        /// Threads used by `fit`. Zero means one per hardware thread.
        std::size_t n_jobs = 0;
    };

    /**
     * @brief Random forest classifier.
     * @tparam T floating-point element type.
     * @tparam D device of the tensors.
     */
    template<class T, device::kind D = device::kind::cpu>
    requires properties::fractional_number<T>
    class random_forest_classifier {
        using tree_type = decision_tree_classifier<T, D>;

        public:
        explicit random_forest_classifier(random_forest_options options = {}) : options_(options) {
            if (options_.n_trees < 1) {
                log::raise<log::code::regressor_option>(
                    "random_forest_classifier()", "n_trees", 1, options_.n_trees);
            }
            tree_type{options_.tree};   // reports bad tree options here, not in fit
        }

        /// Fits x (samples, features) to class indices y (samples) or (samples, 1).
        void fit(const tensor<T, D>& x, const tensor<T, D>& y) {
            const auto table = detail::read_labelled(x, y, "random_forest_classifier::fit()");

            decision_tree_options tree_options = options_.tree;
            if (tree_options.max_features == 0) {
                const auto root = std::sqrt(static_cast<double>(table.data.features));
                tree_options.max_features = std::max<std::size_t>(1, static_cast<std::size_t>(root));
            }

            std::mt19937 master(options_.seed);
            std::vector<std::mt19937::result_type> seeds(options_.n_trees);
            for (auto& seed : seeds) seed = master();

            std::vector<tree_type> trees(options_.n_trees, tree_type{tree_options});
            std::atomic<std::size_t> next{0};
            std::exception_ptr failure;
            std::mutex failure_mutex;
            const auto work = [&] {
                try {
                    for (std::size_t t = next++; t < trees.size(); t = next++) {
                        std::mt19937 rng(seeds[t]);
                        trees[t].grow(table, sample_rows(table.data.rows, rng), rng);
                    }
                } catch (...) {
                    const std::lock_guard lock(failure_mutex);
                    failure = std::current_exception();
                }
            };

            std::size_t jobs = options_.n_jobs != 0 ? options_.n_jobs : std::thread::hardware_concurrency();
            jobs = std::clamp<std::size_t>(jobs, 1, trees.size());
            {
                std::vector<std::jthread> threads;   // joined at the end of this scope
                threads.reserve(jobs - 1);
                for (std::size_t i = 1; i < jobs; ++i) threads.emplace_back(work);
                work();
            }
            if (failure) std::rethrow_exception(failure);
            trees_ = std::move(trees);
        }

        /// Class index of each sample, shape (samples).
        tensor<T, D> predict(const tensor<T, D>& x) const {
            const auto [shares, rows] = average(x, "random_forest_classifier::predict()");
            const std::size_t classes = class_count();
            std::vector<T> out(rows);
            for (std::size_t i = 0; i < rows; ++i) {
                out[i] = static_cast<T>(detail::best_class(shares.data() + i * classes, classes));
            }
            return tensor<T, D>::from_flat({rows}, out);
        }

        /// Mean share of each class over the trees, shape (samples, classes).
        tensor<T, D> predict_proba(const tensor<T, D>& x) const {
            const auto [shares, rows] = average(x, "random_forest_classifier::predict_proba()");
            return tensor<T, D>::from_flat({rows, class_count()}, shares);
        }

        bool fitted() const { return !trees_.empty(); }
        std::size_t class_count() const { return fitted() ? trees_.front().classes_ : 0; }

        private:
        std::pair<std::vector<T>, std::size_t> average(const tensor<T, D>& x, std::string_view where) const {
            if (!fitted()) log::raise<log::code::regressor_not_fitted>(where);
            const auto data = trees_.front().read_query(x, where);
            const std::size_t classes = class_count();
            std::vector<T> shares(data.rows * classes, T{0});
            for (std::size_t i = 0; i < data.rows; ++i) {
                for (const tree_type& tree : trees_) {
                    const T* proba = tree.proba_of(data.x.data() + i * data.features);
                    for (std::size_t c = 0; c < classes; ++c) shares[i * classes + c] += proba[c];
                }
                for (std::size_t c = 0; c < classes; ++c) {
                    shares[i * classes + c] /= static_cast<T>(trees_.size());
                }
            }
            return {std::move(shares), data.rows};
        }

        std::vector<std::size_t> sample_rows(std::size_t count, std::mt19937& rng) const {
            std::vector<std::size_t> rows(count);
            if (options_.bootstrap) {
                std::uniform_int_distribution<std::size_t> draw(0, count - 1);
                for (std::size_t& r : rows) r = draw(rng);
            } else {
                std::iota(rows.begin(), rows.end(), std::size_t{0});
            }
            return rows;
        }

        random_forest_options options_;
        std::vector<tree_type> trees_;
    };
}
