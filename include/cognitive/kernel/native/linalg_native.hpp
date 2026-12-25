#pragma once

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include <cognitive/kernel/native/det_product.hpp>
#include <cognitive/kernel/native/functors.hpp>
#include <cognitive/kernel/native/linalg_native_eig.hpp>
#include <cognitive/kernel/native/linalg_native_factor.hpp>
#include <cognitive/ops/unary_math.hpp>
#include <cognitive/properties/numeric_traits.hpp>

/**
 * @file linalg_native.hpp
 * @brief The built-in linear algebra kernels (any fractional element type, row-major packed matrices).
 *
 * Every backend offers the same functions, so this struct is the model. The factorisations are in
 * linalg_native_factor.hpp, the eigenvalue kernels in linalg_native_eig.hpp, and here:
 *
 *   solve(n, nrhs, a, b, x)     X = A^-1 B for an n x n matrix A and n x nrhs B; returns 0, or the 1-based row
 *                               of the first exactly-zero pivot (the matrix is singular)
 *   det(n, a, out)              the determinant of an n x n matrix into `out` (0 for a singular one); returns 0,
 *                               or a `det_status` (overflow / underflow) when the value cannot be represented
 *   svd(m, n, a, u, s, vh)      reduced SVD of an m x n matrix: u is m x k, s has k values (descending),
 *                               vh is k x n, k = min(m, n); returns 0, or 1 if it did not converge
 *
 * LU with partial pivoting for the first two; one-sided Jacobi (Hestenes) for the SVD, which is slow for big
 * matrices but accurate and needs nothing beyond `+ - * / sqrt` and `<`. Singular vectors of zero singular
 * values are completed to an orthonormal set so `u` and `vh` always have orthonormal columns / rows. The
 * signs of the singular vectors are not unique and may differ from other backends.
 */

namespace cognitive::backend {
    struct native_linalg : native_factor, native_eig {
        /// In-place LU of an n x n row-major matrix with row pivots; returns 0 or the 1-based zero-pivot row.
        template<class T>
        static std::size_t lu_factor(std::size_t n, T* a, std::size_t* pivot, int* sign) {
            if (sign) *sign = 1;
            for (std::size_t k = 0; k < n; ++k) {
                std::size_t best = k;
                for (std::size_t i = k + 1; i < n; ++i) {
                    if (functor::abs{}(a[i * n + k]) > functor::abs{}(a[best * n + k])) best = i;
                }
                pivot[k] = best;
                if (a[best * n + k] == T{}) return k + 1;
                if (best != k) {
                    for (std::size_t j = 0; j < n; ++j) std::swap(a[k * n + j], a[best * n + j]);
                    if (sign) *sign = -*sign;
                }
                for (std::size_t i = k + 1; i < n; ++i) {
                    const T factor = static_cast<T>(a[i * n + k] / a[k * n + k]);
                    a[i * n + k] = factor;
                    for (std::size_t j = k + 1; j < n; ++j) a[i * n + j] = static_cast<T>(a[i * n + j] - factor * a[k * n + j]);
                }
            }
            return 0;
        }

        template<class T>
        static int solve(std::size_t n, std::size_t nrhs, const T* a, const T* b, T* x) {
            std::vector<T> lu(a, a + n * n);
            std::vector<std::size_t> pivot(n);
            if (const std::size_t info = lu_factor(n, lu.data(), pivot.data(), nullptr)) return static_cast<int>(info);
            std::copy(b, b + n * nrhs, x);
            for (std::size_t i = 0; i < n; ++i) {
                if (pivot[i] != i) std::swap_ranges(x + i * nrhs, x + (i + 1) * nrhs, x + pivot[i] * nrhs);
            }
            for (std::size_t i = 0; i < n; ++i) {                          // L y = P b  (unit diagonal)
                for (std::size_t j = 0; j < i; ++j) {
                    for (std::size_t c = 0; c < nrhs; ++c) x[i * nrhs + c] = static_cast<T>(x[i * nrhs + c] - lu[i * n + j] * x[j * nrhs + c]);
                }
            }
            for (std::size_t i = n; i-- > 0;) {                            // U x = y
                for (std::size_t j = i + 1; j < n; ++j) {
                    for (std::size_t c = 0; c < nrhs; ++c) x[i * nrhs + c] = static_cast<T>(x[i * nrhs + c] - lu[i * n + j] * x[j * nrhs + c]);
                }
                for (std::size_t c = 0; c < nrhs; ++c) x[i * nrhs + c] = static_cast<T>(x[i * nrhs + c] / lu[i * n + i]);
            }
            return 0;
        }

        template<class T>
        static int det(std::size_t n, const T* a, T& out) {
            std::vector<T> lu(a, a + n * n);
            std::vector<std::size_t> pivot(n);
            int sign = 1;
            if (lu_factor(n, lu.data(), pivot.data(), &sign)) { out = T{}; return 0; }
            if constexpr (std::floating_point<T>) {
                scaled_product<T> product;                                 // over- and underflow are reported
                product.multiply(sign > 0 ? T{1} : static_cast<T>(-T{1}));
                for (std::size_t i = 0; i < n; ++i) product.multiply(lu[i * n + i]);
                return static_cast<int>(product.finish(out));
            } else {                                                       // other fractional types: plain product
                T d = sign > 0 ? T{1} : static_cast<T>(-T{1});
                for (std::size_t i = 0; i < n; ++i) d = static_cast<T>(d * lu[i * n + i]);
                out = d;
                return 0;
            }
        }

        /// Jacobi SVD of a tall matrix (m >= n): w (m x n) becomes U * diag(s), v (n x n) is accumulated.
        template<class T>
        static bool jacobi_tall(std::size_t m, std::size_t n, std::vector<T>& w, std::vector<T>& v) {
            v.assign(n * n, T{});
            for (std::size_t i = 0; i < n; ++i) v[i * n + i] = T{1};
            const T eps = properties::epsilon<T>();
            // Rotations keep the Frobenius norm, so it is the scale of the whole matrix. A column below
            // `negligible` is rounding noise (rank deficiency): rotating against it never reaches the
            // relative test below, and the sweeps would run out. It is the same floor `svd_tall` uses
            // to decide which singular vectors are missing.
            T frobenius_sq{};
            for (const T x : w) frobenius_sq = static_cast<T>(frobenius_sq + x * x);
            const T negligible = static_cast<T>(eps * static_cast<T>(std::max(m, n)) * functor::sqrt{}(frobenius_sq));
            const T negligible_sq = static_cast<T>(negligible * negligible);
            for (int sweep = 0; sweep < 60; ++sweep) {
                bool rotated = false;
                for (std::size_t p = 0; p + 1 < n; ++p) {
                    for (std::size_t q = p + 1; q < n; ++q) {
                        T alpha{}, beta{}, gamma{};
                        for (std::size_t i = 0; i < m; ++i) {
                            const T wp = w[i * n + p], wq = w[i * n + q];
                            alpha = static_cast<T>(alpha + wp * wp);
                            beta = static_cast<T>(beta + wq * wq);
                            gamma = static_cast<T>(gamma + wp * wq);
                        }
                        if (alpha <= negligible_sq || beta <= negligible_sq) continue;   // a (numerically) zero column
                        if (gamma == T{} || !(functor::abs{}(gamma) > eps * functor::sqrt{}(static_cast<T>(alpha * beta)))) continue;
                        const T zeta = static_cast<T>((beta - alpha) / (T{2} * gamma));
                        const T t = static_cast<T>((zeta < T{} ? -T{1} : T{1}) /
                                                   (functor::abs{}(zeta) + functor::sqrt{}(static_cast<T>(T{1} + zeta * zeta))));
                        const T c = static_cast<T>(T{1} / functor::sqrt{}(static_cast<T>(T{1} + t * t)));
                        const T s = static_cast<T>(c * t);
                        for (std::size_t i = 0; i < m; ++i) {
                            const T wp = w[i * n + p], wq = w[i * n + q];
                            w[i * n + p] = static_cast<T>(c * wp - s * wq);
                            w[i * n + q] = static_cast<T>(s * wp + c * wq);
                        }
                        for (std::size_t i = 0; i < n; ++i) {
                            const T vp = v[i * n + p], vq = v[i * n + q];
                            v[i * n + p] = static_cast<T>(c * vp - s * vq);
                            v[i * n + q] = static_cast<T>(s * vp + c * vq);
                        }
                        rotated = true;
                    }
                }
                if (!rotated) return true;
            }
            return false;
        }

        /// SVD of a tall matrix: u (m x n, orthonormal columns), s (n, descending), v (n x n).
        template<class T>
        static int svd_tall(std::size_t m, std::size_t n, const T* a, std::vector<T>& u, std::vector<T>& s, std::vector<T>& v) {
            std::vector<T> w(a, a + m * n), vv;
            if (!jacobi_tall(m, n, w, vv)) return 1;
            std::vector<T> norms(n);
            for (std::size_t j = 0; j < n; ++j) {
                T sum{};
                for (std::size_t i = 0; i < m; ++i) sum = static_cast<T>(sum + w[i * n + j] * w[i * n + j]);
                norms[j] = functor::sqrt{}(sum);
            }
            std::vector<std::size_t> order(n);
            std::iota(order.begin(), order.end(), std::size_t{0});
            std::stable_sort(order.begin(), order.end(), [&](std::size_t x, std::size_t y) { return norms[y] < norms[x]; });
            s.assign(n, T{});
            u.assign(m * n, T{});
            v.assign(n * n, T{});
            const T eps = properties::epsilon<T>();
            const T floor_value = static_cast<T>(eps * static_cast<T>(std::max(m, n)) * (n ? norms[order[0]] : T{}));
            std::vector<std::size_t> missing;
            for (std::size_t k = 0; k < n; ++k) {
                const std::size_t j = order[k];
                s[k] = norms[j];
                for (std::size_t i = 0; i < n; ++i) v[i * n + k] = vv[i * n + j];
                if (norms[j] > floor_value) {
                    for (std::size_t i = 0; i < m; ++i) u[i * n + k] = static_cast<T>(w[i * n + j] / norms[j]);
                } else {
                    missing.push_back(k);
                }
            }
            for (const std::size_t k : missing) complete_column(m, n, u, k, missing);
            return 0;
        }

        /// Fill column k of u (m x n) with a unit vector orthogonal to every other finished column.
        template<class T>
        static void complete_column(std::size_t m, std::size_t n, std::vector<T>& u, std::size_t k,
                                    const std::vector<std::size_t>& unfinished) {
            const auto finished = [&](std::size_t c) {
                return c < k ? true : (std::find(unfinished.begin(), unfinished.end(), c) == unfinished.end());
            };
            std::vector<T> best(m);
            T best_norm{};
            for (std::size_t t = 0; t < m; ++t) {
                std::vector<T> e(m, T{});
                e[t] = T{1};
                for (int pass = 0; pass < 2; ++pass) {                     // twice for stability
                    for (std::size_t c = 0; c < n; ++c) {
                        if (c == k || !finished(c)) continue;
                        T dot{};
                        for (std::size_t i = 0; i < m; ++i) dot = static_cast<T>(dot + e[i] * u[i * n + c]);
                        for (std::size_t i = 0; i < m; ++i) e[i] = static_cast<T>(e[i] - dot * u[i * n + c]);
                    }
                }
                T norm_sq{};
                for (std::size_t i = 0; i < m; ++i) norm_sq = static_cast<T>(norm_sq + e[i] * e[i]);
                const T norm = functor::sqrt{}(norm_sq);
                if (norm > best_norm) { best_norm = norm; best = e; }
            }
            for (std::size_t i = 0; i < m; ++i) u[i * n + k] = best_norm > T{} ? static_cast<T>(best[i] / best_norm) : T{};
        }

        template<class T>
        static int svd(std::size_t m, std::size_t n, const T* a, T* u, T* s, T* vh) {
            const std::size_t k = std::min(m, n);
            if (k == 0) return 0;
            std::vector<T> uu, ss, vv;
            if (m >= n) {
                if (const int info = svd_tall(m, n, a, uu, ss, vv)) return info;       // uu m x n, vv n x n
                std::copy(uu.begin(), uu.end(), u);
                for (std::size_t r = 0; r < n; ++r) {
                    for (std::size_t c = 0; c < n; ++c) vh[r * n + c] = vv[c * n + r];
                }
            } else {
                std::vector<T> at(n * m);                                                // A^T is tall (n x m)
                for (std::size_t i = 0; i < m; ++i) {
                    for (std::size_t j = 0; j < n; ++j) at[j * m + i] = a[i * n + j];
                }
                if (const int info = svd_tall(n, m, at.data(), uu, ss, vv)) return info;  // uu n x m, vv m x m
                for (std::size_t i = 0; i < m; ++i) {                                     // U = V', Vh = U'^T
                    for (std::size_t c = 0; c < m; ++c) u[i * m + c] = vv[i * m + c];
                }
                for (std::size_t r = 0; r < m; ++r) {
                    for (std::size_t c = 0; c < n; ++c) vh[r * n + c] = uu[c * m + r];
                }
            }
            std::copy(ss.begin(), ss.end(), s);
            return 0;
        }
    };
}
