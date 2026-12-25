#pragma once

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <utility>
#include <vector>

#include <cognitive/ops/unary_math.hpp>

/**
 * @file linalg_native_factor.hpp
 * @brief Built-in Cholesky, QR and LU kernels (row-major packed matrices, any fractional element type).
 *
 *   cholesky(n, a, l)        a = l l^T, l lower triangular (reads the lower triangle of a); returns 0, or the
 *                            1-based order of the first pivot that is not positive
 *   qr(m, n, a, q, r)        reduced QR by Householder reflectors: q is m x k, r is k x n, k = min(m, n)
 *   lu(m, n, a, p, l, u)     a = p l u with partial pivoting: p is m x m, l is m x k (unit diagonal), u is k x n.
 *                            A singular matrix is fine: it gives a zero on the diagonal of u
 */

namespace cognitive::backend {
    /// Turns `v` into the unit vector of the Householder reflector `H = I - 2 v v^T` that maps the old `v`
    /// to `(beta, 0, ...)`. Returns false (H = I, beta = 0) for a zero vector. Scaled, so no overflow.
    template<class T>
    bool householder(std::vector<T>& v, T& beta) {
        beta = T{};
        T scale{};
        for (const T& x : v) scale = std::max(scale, static_cast<T>(functor::abs{}(x)));
        if (scale == T{}) return false;
        const auto length = [&] {
            T sum{};
            for (const T& x : v) sum = static_cast<T>(sum + x * x);
            return static_cast<T>(functor::sqrt{}(sum));
        };
        for (T& x : v) x = static_cast<T>(x / scale);
        T alpha = length();
        if (!(v[0] < T{})) alpha = static_cast<T>(-alpha);   // opposite sign of v[0]: no cancellation
        v[0] = static_cast<T>(v[0] - alpha);
        const T norm = length();
        for (T& x : v) x = static_cast<T>(x / norm);
        beta = static_cast<T>(alpha * scale);
        return true;
    }

    /// `M <- (I - 2 v v^T) M` on rows `row0 ...` and columns `[c0, c1)` of a row-major matrix with `cols` columns.
    template<class T>
    void reflect_left(T* m, std::size_t cols, const std::vector<T>& v, std::size_t row0, std::size_t c0, std::size_t c1) {
        for (std::size_t c = c0; c < c1; ++c) {
            T dot{};
            for (std::size_t i = 0; i < v.size(); ++i) dot = static_cast<T>(dot + v[i] * m[(row0 + i) * cols + c]);
            const T twice = static_cast<T>(dot + dot);
            for (std::size_t i = 0; i < v.size(); ++i) {
                m[(row0 + i) * cols + c] = static_cast<T>(m[(row0 + i) * cols + c] - twice * v[i]);
            }
        }
    }

    /// `M <- M (I - 2 v v^T)` on columns `col0 ...` and rows `[r0, r1)`.
    template<class T>
    void reflect_right(T* m, std::size_t cols, const std::vector<T>& v, std::size_t col0, std::size_t r0, std::size_t r1) {
        for (std::size_t r = r0; r < r1; ++r) {
            T dot{};
            for (std::size_t i = 0; i < v.size(); ++i) dot = static_cast<T>(dot + m[r * cols + col0 + i] * v[i]);
            const T twice = static_cast<T>(dot + dot);
            for (std::size_t i = 0; i < v.size(); ++i) {
                m[r * cols + col0 + i] = static_cast<T>(m[r * cols + col0 + i] - twice * v[i]);
            }
        }
    }

    struct native_factor {
        template<class T>
        static int cholesky(std::size_t n, const T* a, T* l) {
            std::fill(l, l + n * n, T{});
            for (std::size_t j = 0; j < n; ++j) {
                T d = a[j * n + j];
                for (std::size_t k = 0; k < j; ++k) d = static_cast<T>(d - l[j * n + k] * l[j * n + k]);
                if (!(T{} < d)) return static_cast<int>(j) + 1;
                l[j * n + j] = static_cast<T>(functor::sqrt{}(d));
                for (std::size_t i = j + 1; i < n; ++i) {
                    T s = a[i * n + j];
                    for (std::size_t k = 0; k < j; ++k) s = static_cast<T>(s - l[i * n + k] * l[j * n + k]);
                    l[i * n + j] = static_cast<T>(s / l[j * n + j]);
                }
            }
            return 0;
        }

        template<class T>
        static int qr(std::size_t m, std::size_t n, const T* a, T* q, T* r) {
            const std::size_t k = std::min(m, n);
            std::vector<T> w(a, a + m * n);
            std::vector<std::vector<T>> reflectors(k);
            for (std::size_t j = 0; j < k; ++j) {
                std::vector<T> v(m - j);
                for (std::size_t i = j; i < m; ++i) v[i - j] = w[i * n + j];
                T beta{};
                if (!householder(v, beta)) continue;
                reflect_left(w.data(), n, v, j, j + 1, n);
                w[j * n + j] = beta;
                for (std::size_t i = j + 1; i < m; ++i) w[i * n + j] = T{};
                reflectors[j] = std::move(v);
            }
            std::copy(w.begin(), w.begin() + static_cast<std::ptrdiff_t>(k * n), r);
            std::fill(q, q + m * k, T{});
            for (std::size_t i = 0; i < k; ++i) q[i * k + i] = T{1};
            for (std::size_t j = k; j-- > 0;) {
                if (!reflectors[j].empty()) reflect_left(q, k, reflectors[j], j, 0, k);
            }
            return 0;
        }

        template<class T>
        static int lu(std::size_t m, std::size_t n, const T* a, T* p, T* l, T* u) {
            const std::size_t k = std::min(m, n);
            std::vector<T> w(a, a + m * n);
            std::vector<std::size_t> row(m);                       // row[i]: the row of a now at position i
            std::iota(row.begin(), row.end(), std::size_t{0});
            for (std::size_t j = 0; j < k; ++j) {
                std::size_t best = j;
                for (std::size_t i = j + 1; i < m; ++i) {
                    if (functor::abs{}(w[i * n + j]) > functor::abs{}(w[best * n + j])) best = i;
                }
                if (w[best * n + j] == T{}) continue;              // nothing to eliminate in this column
                if (best != j) {
                    for (std::size_t c = 0; c < n; ++c) std::swap(w[j * n + c], w[best * n + c]);
                    std::swap(row[j], row[best]);
                }
                for (std::size_t i = j + 1; i < m; ++i) {
                    const T factor = static_cast<T>(w[i * n + j] / w[j * n + j]);
                    w[i * n + j] = factor;
                    for (std::size_t c = j + 1; c < n; ++c) w[i * n + c] = static_cast<T>(w[i * n + c] - factor * w[j * n + c]);
                }
            }
            std::fill(p, p + m * m, T{});
            for (std::size_t i = 0; i < m; ++i) p[row[i] * m + i] = T{1};
            for (std::size_t i = 0; i < m; ++i) {
                for (std::size_t c = 0; c < k; ++c) l[i * k + c] = i > c ? w[i * n + c] : (i == c ? T{1} : T{});
            }
            for (std::size_t i = 0; i < k; ++i) {
                for (std::size_t c = 0; c < n; ++c) u[i * n + c] = c >= i ? w[i * n + c] : T{};
            }
            return 0;
        }
    };
}
