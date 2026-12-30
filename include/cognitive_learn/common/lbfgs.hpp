#pragma once

/**
 * @file common/lbfgs.hpp
 * @brief Limited-memory BFGS for smooth convex objectives on the host.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <deque>
#include <numeric>
#include <utility>
#include <vector>

#include <cognitive_learn/module.hpp>

namespace cognitive::learn::detail {
    struct lbfgs_result {
        std::size_t iterations = 0;
        bool converged = false;
    };

    /**
     * @brief Minimises `objective(x, gradient) -> value`, starting at `x`.
     * Stops when no gradient entry is larger than `tol` in size.
     */
    template<class Objective>
    lbfgs_result lbfgs(std::vector<double>& x, Objective objective, std::size_t max_iter, double tol) {
        constexpr std::size_t memory = 10;
        struct pair { std::vector<double> s, y; double rho; };

        const std::size_t n = x.size();
        const auto dot = [](const std::vector<double>& a, const std::vector<double>& b) {
            return std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
        };
        const auto small = [tol](const std::vector<double>& g) {
            return std::all_of(g.begin(), g.end(), [tol](double v) { return std::abs(v) <= tol; });
        };

        std::vector<double> g(n), next_x(n), next_g(n), direction(n), alpha(memory);
        std::deque<pair> history;
        double value = objective(x, g);
        lbfgs_result result{0, small(g)};

        while (!result.converged && result.iterations < max_iter) {
            // Two-loop recursion: direction = -H g.
            direction = g;
            for (std::size_t i = history.size(); i-- > 0;) {
                alpha[i] = history[i].rho * dot(history[i].s, direction);
                for (std::size_t j = 0; j < n; ++j) direction[j] -= alpha[i] * history[i].y[j];
            }
            const double scale = history.empty()
                ? 1.0 / std::max(1.0, std::sqrt(dot(g, g)))
                : 1.0 / (history.back().rho * dot(history.back().y, history.back().y));
            for (double& v : direction) v *= scale;
            for (std::size_t i = 0; i < history.size(); ++i) {
                const double beta = history[i].rho * dot(history[i].y, direction);
                for (std::size_t j = 0; j < n; ++j) direction[j] += (alpha[i] - beta) * history[i].s[j];
            }
            for (double& v : direction) v = -v;

            // Backtracking until the value decreases enough.
            const double slope = dot(g, direction);
            double step = 1.0;
            double next = value;
            bool accepted = false;
            for (int attempt = 0; attempt < 50 && !accepted; ++attempt, step *= 0.5) {
                for (std::size_t j = 0; j < n; ++j) next_x[j] = x[j] + step * direction[j];
                next = objective(next_x, next_g);
                accepted = next <= value + 1e-4 * step * slope;
            }
            if (!accepted) break;   // no progress possible at this precision
            ++result.iterations;

            pair p{std::vector<double>(n), std::vector<double>(n), 0.0};
            for (std::size_t j = 0; j < n; ++j) {
                p.s[j] = next_x[j] - x[j];
                p.y[j] = next_g[j] - g[j];
            }
            const double sy = dot(p.s, p.y);
            if (sy > 1e-300) {
                p.rho = 1.0 / sy;
                history.push_back(std::move(p));
                if (history.size() > memory) history.pop_front();
            }
            x.swap(next_x);
            g.swap(next_g);
            value = next;
            result.converged = small(g);
        }
        return result;
    }
}
