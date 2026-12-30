#pragma once

/**
 * @file regression/extra_trees_regressor.hpp
 * @brief Extremely randomised trees: a forest with random split thresholds.
 *
 *     extra_trees_regressor<double> forest({.n_trees = 100});
 *     forest.fit(x, y);
 *     auto y_pred = forest.predict(x_new);
 *
 * Unlike a random forest, every tree sees all samples by default and each tried feature gets one
 * random threshold, so training needs no sorting. `tree.splitter` is always `random`.
 */

#include <cstddef>

#include <cognitive_learn/regression/random_forest_regressor.hpp>

namespace cognitive::learn::regression {
    /// Hyperparameters of `extra_trees_regressor`.
    struct extra_trees_options {
        std::size_t n_trees = 100;
        bool bootstrap = false;
        unsigned seed = 42;
        decision_tree_options tree = {};
        /// Threads used by `fit`. Zero means one per hardware thread.
        std::size_t n_jobs = 0;
    };

    /**
     * @brief Extra trees regressor.
     * @tparam T floating-point element type.
     * @tparam D device of the tensors.
     */
    template<class T, device::kind D = device::kind::cpu>
    requires properties::fractional_number<T>
    class extra_trees_regressor : public random_forest_regressor<T, D> {
        public:
        explicit extra_trees_regressor(extra_trees_options options = {})
            : random_forest_regressor<T, D>(forest_options(options), "extra_trees_regressor") {}

        private:
        static random_forest_options forest_options(extra_trees_options o) {
            o.tree.splitter = tree_splitter::random;
            return {o.n_trees, o.bootstrap, o.seed, o.tree, o.n_jobs};
        }
    };
}
