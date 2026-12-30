#pragma once

/**
 * @file classification/extra_trees_classifier.hpp
 * @brief Extremely randomised trees for classification.
 *
 *     extra_trees_classifier<double> forest({.n_trees = 100});
 *     forest.fit(x, y);
 *     auto labels = forest.predict(x_new);
 *
 * Every tree sees all samples by default and each tried feature gets one random threshold.
 * `tree.max_features = 0` means the square root of the feature count. `tree.splitter` is always `random`.
 */

#include <cstddef>

#include <cognitive_learn/classification/random_forest_classifier.hpp>

namespace cognitive::learn::classification {
    /// Hyperparameters of `extra_trees_classifier`.
    struct extra_trees_options {
        std::size_t n_trees = 100;
        bool bootstrap = false;
        unsigned seed = 42;
        decision_tree_options tree = {};
        /// Threads used by `fit`. Zero means one per hardware thread.
        std::size_t n_jobs = 0;
    };

    /**
     * @brief Extra trees classifier.
     * @tparam T floating-point element type.
     * @tparam D device of the tensors.
     */
    template<class T, device::kind D = device::kind::cpu>
    requires properties::fractional_number<T>
    class extra_trees_classifier : public random_forest_classifier<T, D> {
        public:
        explicit extra_trees_classifier(extra_trees_options options = {})
            : random_forest_classifier<T, D>(forest_options(options), "extra_trees_classifier") {}

        private:
        static random_forest_options forest_options(extra_trees_options o) {
            o.tree.splitter = tree_splitter::random;
            return {o.n_trees, o.bootstrap, o.seed, o.tree, o.n_jobs};
        }
    };
}
