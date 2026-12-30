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

#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <cognitive_learn/common/forest.hpp>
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
        public:
        /**
         * @brief Creates an unfitted forest.
         * @param options size of the forest and tree options.
         */
        explicit random_forest_regressor(random_forest_options options = {})
            : random_forest_regressor(options, "random_forest_regressor") {}

        /**
         * @brief Trains all trees, replacing any previous forest.
         * @param x inputs of shape (samples, features).
         * @param y targets of shape (samples) or (samples, 1).
         */
        void fit(const tensor<T, D>& x, const tensor<T, D>& y) {
            const auto data = detail::read_training(x, y, where("::fit()"));
            trees_ = cognitive::learn::detail::grow_forest(
                data, options_.n_trees, options_.bootstrap, options_.seed, options_.n_jobs,
                detail::to_cart(options_.tree),
                [&] { return cognitive::learn::detail::mse_criterion<T>(data.y); });
        }

        /**
         * @brief Predicts the mean of the trees.
         * @param x inputs of shape (samples, features).
         * @return predictions of shape (samples).
         */
        tensor<T, D> predict(const tensor<T, D>& x) const {
            const std::string at = where("::predict()");
            if (!fitted()) log::raise<log::code::regressor_not_fitted>(at);
            const auto data = detail::read_query(x, trees_.front().features(), at);

            std::vector<T> out(data.rows, T{0});
            for (std::size_t i = 0; i < data.rows; ++i) {
                for (const auto& tree : trees_) out[i] += *tree.value_of(data.x.data() + i * data.features);
                out[i] /= static_cast<T>(trees_.size());
            }
            return tensor<T, D>::from_flat({data.rows}, out);
        }

        /// True once `fit` has succeeded.
        bool fitted() const { return !trees_.empty(); }

        protected:
        /// @param name class name for error messages, a string literal.
        random_forest_regressor(random_forest_options options, std::string_view name)
            : options_(options), name_(name) {
            const std::string at = where("()");
            if (options_.n_trees < 1) {
                log::raise<log::code::regressor_option>(at, "n_trees", 1, options_.n_trees);
            }
            cognitive::learn::detail::check_cart_options(detail::to_cart(options_.tree), at);
        }

        private:
        std::string where(std::string_view function) const { return std::string(name_) + std::string(function); }

        random_forest_options options_;
        std::string_view name_;
        std::vector<cognitive::learn::detail::cart<T>> trees_;
    };
}
