#pragma once

/**
 * @file regression/random_forest_regressor.hpp
 * @brief Random forest: the mean of many regression trees.
 *
 *     random_forest_regressor<double> forest({.n_trees = 100, .tree = {.max_depth = 8}});
 *     forest.fit(x, y);
 *     auto y_pred = forest.predict(x_new);
 *
 * Every tree is trained on a bootstrap sample (same size, drawn with replacement). Set
 * `tree.max_features` to also draw the features at each node; zero uses all of them.
 * The same `seed` and data give the same forest with the same standard library.
 * Trees are trained in parallel on host threads (`n_jobs`). Each tree has its own seed, drawn from
 * `seed` before the threads start, so the result does not depend on `n_jobs`. `tree.seed` is not used.
 */

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>
#include <numeric>
#include <random>
#include <thread>
#include <utility>
#include <vector>

#include <cognitive_learn/regression/decision_tree_regressor.hpp>

namespace cognitive::learn::regression {
    /// Hyperparameters of `random_forest_regressor`.
    struct random_forest_options {
        /// Number of trees, at least 1.
        std::size_t n_trees = 100;
        /// Train each tree on a bootstrap sample instead of the whole data.
        bool bootstrap = true;
        /// Seed of the bootstrap and feature draws.
        unsigned seed = 42;
        /// Options of every tree.
        decision_tree_options tree = {};
        /// Threads used by `fit`. Zero means one per hardware thread.
        std::size_t n_jobs = 0;
    };

    /**
     * @brief Random forest regressor.
     * @tparam T floating-point element type.
     * @tparam D device of the tensors.
     */
    template<class T, device::kind D = device::kind::cpu>
    requires properties::fractional_number<T>
    class random_forest_regressor {
        using tree_type = decision_tree_regressor<T, D>;

        public:
        /**
         * @brief Creates an unfitted forest.
         * @param options size of the forest and tree options.
         */
        explicit random_forest_regressor(random_forest_options options = {}) : options_(options) {
            if (options_.n_trees < 1) {
                log::raise<log::code::regressor_option>(
                    "random_forest_regressor()", "n_trees", 1, options_.n_trees);
            }
            tree_type{options_.tree};   // reports bad tree options here, not in fit
        }

        /**
         * @brief Trains all trees, replacing any previous forest.
         * @param x inputs of shape (samples, features).
         * @param y targets of shape (samples) or (samples, 1).
         */
        void fit(const tensor<T, D>& x, const tensor<T, D>& y) {
            const auto data = detail::read_training(x, y, "random_forest_regressor::fit()");
            std::mt19937 master(options_.seed);
            std::vector<std::mt19937::result_type> seeds(options_.n_trees);
            for (auto& seed : seeds) seed = master();

            std::vector<tree_type> trees(options_.n_trees, tree_type{options_.tree});

            std::atomic<std::size_t> next{0};
            std::exception_ptr failure;
            std::mutex failure_mutex;
            const auto work = [&] {
                try {
                    for (std::size_t t = next++; t < trees.size(); t = next++) {
                        std::mt19937 rng(seeds[t]);
                        trees[t].grow(data, sample_rows(data.rows, rng), rng);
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

        /**
         * @brief Predicts the mean of the trees.
         * @param x inputs of shape (samples, features).
         * @return predictions of shape (samples).
         */
        tensor<T, D> predict(const tensor<T, D>& x) const {
            constexpr auto where = "random_forest_regressor::predict()";
            if (!fitted()) log::raise<log::code::regressor_not_fitted>(where);
            const auto data = detail::read_inputs(x, where);
            const std::size_t d = trees_.front().features_;
            if (data.features != d) log::raise<log::code::regressor_features>(where, d, data.features);

            std::vector<T> out(data.rows, T{0});
            for (std::size_t i = 0; i < data.rows; ++i) {
                for (const tree_type& tree : trees_) out[i] += tree.value_of(data.x.data() + i * d);
                out[i] /= static_cast<T>(trees_.size());
            }
            return tensor<T, D>::from_flat({data.rows}, out);
        }

        /// True once `fit` has succeeded.
        bool fitted() const { return !trees_.empty(); }

        private:
        /// Sample indices of one tree.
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
