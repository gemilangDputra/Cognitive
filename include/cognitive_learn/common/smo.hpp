#pragma once

/**
 * @file common/smo.hpp
 * @brief The SMO solver and kernels shared by `svc_classifier` and `svr_regressor`, as in LIBSVM.
 *
 *     minimise  0.5 a'Qa + p'a    with  0 <= a_t <= C  and  sum(s_t a_t) constant
 *
 * Variable t belongs to sample t % n, has sign s_t, and Q_tu = s_t s_u K(t % n, u % n).
 * SVC uses n variables (s = the labels), SVR uses 2n (alpha with s = +1, then alpha* with s = -1).
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace cognitive::learn {
    /// Kernel of the support vector models.
    enum class svm_kernel { linear, rbf, polynomial };

    namespace svm {
        struct kernel_params {
            svm_kernel kind;
            double gamma;
            unsigned degree;
            double coef0;

            template<class T>
            double operator()(const T* a, const T* b, std::size_t d) const {
                double sum = 0.0;
                if (kind == svm_kernel::rbf) {
                    for (std::size_t j = 0; j < d; ++j) {
                        const double diff = static_cast<double>(a[j]) - static_cast<double>(b[j]);
                        sum += diff * diff;
                    }
                    return std::exp(-gamma * sum);
                }
                for (std::size_t j = 0; j < d; ++j) sum += static_cast<double>(a[j]) * static_cast<double>(b[j]);
                if (kind == svm_kernel::linear) return sum;
                return std::pow(gamma * sum + coef0, static_cast<double>(degree));
            }
        };

        /// 1 / (features * variance of x), the meaning of `gamma = 0`.
        template<class T>
        double scale_gamma(const std::vector<T>& x, std::size_t features) {
            double mean = 0.0, spread = 0.0, count = 0.0;
            for (const T value : x) {
                const double delta = static_cast<double>(value) - mean;
                mean += delta / ++count;
                spread += delta * (static_cast<double>(value) - mean);
            }
            const double variance = count > 0.0 ? spread / count : 0.0;
            return variance > 0.0 ? 1.0 / (static_cast<double>(features) * variance) : 1.0;
        }

        /// Kernel rows of the training samples, computed when first needed and kept.
        template<class T>
        class kernel_cache {
            public:
            kernel_cache(const std::vector<T>& x, std::size_t rows, std::size_t features, kernel_params kernel)
                : x_(x), features_(features), kernel_(kernel), rows_(rows), diagonal_(rows) {
                for (std::size_t i = 0; i < rows; ++i) diagonal_[i] = kernel_(at(i), at(i), features_);
            }

            std::size_t size() const { return rows_.size(); }
            double diagonal(std::size_t i) const { return diagonal_[i]; }

            const std::vector<double>& row(std::size_t i) {
                auto& values = rows_[i];
                if (values.empty()) {
                    values.resize(rows_.size());
                    for (std::size_t r = 0; r < rows_.size(); ++r) values[r] = kernel_(at(i), at(r), features_);
                }
                return values;
            }

            private:
            const T* at(std::size_t i) const { return x_.data() + i * features_; }

            const std::vector<T>& x_;
            std::size_t features_;
            kernel_params kernel_;
            std::vector<std::vector<double>> rows_;
            std::vector<double> diagonal_;
        };

        struct smo_result {
            std::vector<double> a;
            double rho = 0.0;
            std::size_t iterations = 0;
            bool converged = false;
        };

        /// @param p linear term, one per variable.
        /// @param sign `sign(t)` returns +1.0 or -1.0.
        template<class T, class Sign>
        smo_result solve_smo(kernel_cache<T>& kernel, std::vector<double> p, Sign sign, double C, double tol,
                             std::size_t max_iter) {
            constexpr double infinity = std::numeric_limits<double>::infinity();
            constexpr double tiny = 1e-12;
            const std::size_t n = kernel.size(), size = p.size();
            std::vector<double> gradient = std::move(p);
            smo_result out;
            out.a.assign(size, 0.0);
            auto& a = out.a;

            while (out.iterations < max_iter) {
                // Working set with second-order information (Fan, Chen and Lin, 2005).
                double up = -infinity, low = -infinity;
                std::size_t i = size, j = size;
                for (std::size_t t = 0; t < size; ++t) {
                    const bool movable = sign(t) > 0 ? a[t] < C : a[t] > 0.0;
                    if (movable && -sign(t) * gradient[t] >= up) {
                        up = -sign(t) * gradient[t];
                        i = t;
                    }
                }
                if (i == size) { out.converged = true; break; }
                const std::vector<double>& ki = kernel.row(i % n);
                double best = infinity;
                for (std::size_t t = 0; t < size; ++t) {
                    const bool movable = sign(t) > 0 ? a[t] > 0.0 : a[t] < C;
                    if (!movable) continue;
                    low = std::max(low, sign(t) * gradient[t]);
                    const double difference = up + sign(t) * gradient[t];
                    if (difference <= 0.0) continue;
                    double curve = kernel.diagonal(i % n) + kernel.diagonal(t % n) - 2.0 * ki[t % n];
                    if (curve <= 0.0) curve = tiny;
                    const double gain = -difference * difference / curve;
                    if (gain <= best) {
                        best = gain;
                        j = t;
                    }
                }
                if (up + low < tol || j == size) { out.converged = true; break; }
                ++out.iterations;

                const std::vector<double>& kj = kernel.row(j % n);
                const double old_i = a[i], old_j = a[j];
                double curve = kernel.diagonal(i % n) + kernel.diagonal(j % n) - 2.0 * ki[j % n];
                if (curve <= 0.0) curve = tiny;

                // Solve the two-variable problem, then move back into the box.
                if (sign(i) != sign(j)) {
                    const double delta = (-gradient[i] - gradient[j]) / curve;
                    const double difference = a[i] - a[j];
                    a[i] += delta;
                    a[j] += delta;
                    if (difference > 0.0) {
                        if (a[j] < 0.0) { a[j] = 0.0; a[i] = difference; }
                        if (a[i] > C) { a[i] = C; a[j] = C - difference; }
                    } else {
                        if (a[i] < 0.0) { a[i] = 0.0; a[j] = -difference; }
                        if (a[j] > C) { a[j] = C; a[i] = C + difference; }
                    }
                } else {
                    const double delta = (gradient[i] - gradient[j]) / curve;
                    const double sum = a[i] + a[j];
                    a[i] -= delta;
                    a[j] += delta;
                    if (sum > C) {
                        if (a[i] > C) { a[i] = C; a[j] = sum - C; }
                        if (a[j] > C) { a[j] = C; a[i] = sum - C; }
                    } else {
                        if (a[j] < 0.0) { a[j] = 0.0; a[i] = sum; }
                        if (a[i] < 0.0) { a[i] = 0.0; a[j] = sum; }
                    }
                }

                const double step_i = sign(i) * (a[i] - old_i);
                const double step_j = sign(j) * (a[j] - old_j);
                for (std::size_t t = 0; t < size; ++t) {
                    gradient[t] += sign(t) * (ki[t % n] * step_i + kj[t % n] * step_j);
                }
            }

            // Offset: the mean over free variables, else the middle of the allowed range.
            double upper = infinity, lower = -infinity, free_sum = 0.0;
            std::size_t free_count = 0;
            for (std::size_t t = 0; t < size; ++t) {
                const double value = sign(t) * gradient[t];
                if (a[t] >= C) {
                    if (sign(t) < 0) upper = std::min(upper, value);
                    else lower = std::max(lower, value);
                } else if (a[t] <= 0.0) {
                    if (sign(t) > 0) upper = std::min(upper, value);
                    else lower = std::max(lower, value);
                } else {
                    free_sum += value;
                    ++free_count;
                }
            }
            out.rho = free_count != 0 ? free_sum / static_cast<double>(free_count) : (upper + lower) / 2.0;
            return out;
        }
    }
}
