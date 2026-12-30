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
#include <cmath>
#include <cstddef>
#include <string_view>
#include <vector>

#include <cognitive_learn/classification/decision_tree_classifier.hpp>
#include <cognitive_learn/common/forest.hpp>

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
    class random_forest_classifier : public classifier_base<random_forest_classifier<T, D>, T, D> {
        using base = classifier_base<random_forest_classifier<T, D>, T, D>;
        friend base;

        public:
        explicit random_forest_classifier(random_forest_options options = {})
            : random_forest_classifier(options, "random_forest_classifier") {}

        /// Fits x (samples, features) to class indices y (samples) or (samples, 1).
        void fit(const tensor<T, D>& x, const tensor<T, D>& y) {
            const auto table = detail::read_labelled(x, y, this->where("::fit()"));

            auto tree_options = detail::to_cart(options_.tree);
            if (tree_options.max_features == 0) {
                const auto root = std::sqrt(static_cast<double>(table.data.features));
                tree_options.max_features = std::max<std::size_t>(1, static_cast<std::size_t>(root));
            }

            trees_ = cognitive::learn::detail::grow_forest(
                table.data, options_.n_trees, options_.bootstrap, options_.seed, options_.n_jobs, tree_options,
                [&] {
                    return cognitive::learn::detail::class_criterion<T>(
                        table.labels, table.classes, options_.tree.criterion);
                });
            this->set_fitted(table.data.features, table.classes);
        }

        protected:
        /// @param name class name for error messages, a string literal.
        random_forest_classifier(random_forest_options options, std::string_view name)
            : base(name), options_(options) {
            const auto at = this->where("()");
            if (options_.n_trees < 1) {
                log::raise<log::code::regressor_option>(at, "n_trees", 1, options_.n_trees);
            }
            cognitive::learn::detail::check_cart_options(detail::to_cart(options_.tree), at);
        }

        private:
        void probabilities(const regression::detail::table<T>& data, std::vector<T>& out) const {
            const std::size_t classes = this->classes_;
            for (std::size_t i = 0; i < data.rows; ++i) {
                for (const auto& tree : trees_) {
                    const T* shares = tree.value_of(data.x.data() + i * data.features);
                    for (std::size_t c = 0; c < classes; ++c) out[i * classes + c] += shares[c];
                }
                for (std::size_t c = 0; c < classes; ++c) out[i * classes + c] /= static_cast<T>(trees_.size());
            }
        }

        random_forest_options options_;
        std::vector<cognitive::learn::detail::cart<T>> trees_;
    };
}
