#pragma once

/**
 * @file common/forest.hpp
 * @brief Parallel training shared by random forests and extra trees.
 */

#include <cstddef>
#include <numeric>
#include <random>
#include <vector>

#include <cognitive_learn/common/cart.hpp>
#include <cognitive_learn/common/parallel.hpp>

namespace cognitive::learn::detail {
    /**
     * @brief Trains `n_trees` trees.
     * Each tree has its own seed, drawn from `seed` before the threads start,
     * so the result does not depend on `n_jobs`.
     * @param make_criterion called once per tree.
     */
    template<class T, class MakeCriterion>
    std::vector<cart<T>> grow_forest(const table<T>& data, std::size_t n_trees, bool bootstrap, unsigned seed,
                                     std::size_t n_jobs, const cart_options& options,
                                     MakeCriterion make_criterion) {
        std::mt19937 master(seed);
        std::vector<std::mt19937::result_type> seeds(n_trees);
        for (auto& s : seeds) s = master();

        std::vector<cart<T>> trees(n_trees);
        parallel_for(n_trees, n_jobs, [&] {
            return [&](std::size_t t) {
                std::mt19937 rng(seeds[t]);
                std::vector<std::size_t> rows(data.rows);
                if (bootstrap) {
                    std::uniform_int_distribution<std::size_t> draw(0, data.rows - 1);
                    for (std::size_t& r : rows) r = draw(rng);
                } else {
                    std::iota(rows.begin(), rows.end(), std::size_t{0});
                }
                auto criterion = make_criterion();
                trees[t].grow(data, std::move(rows), criterion, options, rng);
            };
        });
        return trees;
    }
}
