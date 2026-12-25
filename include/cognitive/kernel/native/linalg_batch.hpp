#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <cognitive/properties/numeric_traits.hpp>

/**
 * @file linalg_batch.hpp
 * @brief Loops over packed row-major batches used by the linear algebra operations (no autograd).
 */

namespace cognitive::detail {
    /// Writes ones on the diagonal of `count` zeroed n x n matrices.
    template<class T>
    void identity_batch(T* out, std::size_t n, std::size_t count) {
        for (std::size_t k = 0; k < count; ++k) {
            for (std::size_t i = 0; i < n; ++i) out[k * n * n + i * n + i] = T{1};
        }
    }

    template<class T>
    void trace_batch(const T* a, std::size_t m, std::size_t n, std::size_t count, T* out) {
        const std::size_t k = std::min(m, n);
        for (std::size_t b = 0; b < count; ++b) {
            T sum{};
            for (std::size_t i = 0; i < k; ++i) sum = static_cast<T>(sum + a[b * m * n + i * n + i]);
            out[b] = sum;
        }
    }

    /// Gradient of `trace_batch`: `g[b]` on the diagonal of matrix b of the zeroed `out`.
    template<class T>
    void trace_batch_backward(const T* g, std::size_t m, std::size_t n, std::size_t count, T* out) {
        const std::size_t k = std::min(m, n);
        for (std::size_t b = 0; b < count; ++b) {
            for (std::size_t i = 0; i < k; ++i) out[b * m * n + i * n + i] = g[b];
        }
    }

    /// Number of the `k` descending singular values above `limit` (and above zero).
    template<class T>
    std::int64_t count_above(const T* s, std::size_t k, const T& limit) {
        std::int64_t count = 0;
        for (std::size_t i = 0; i < k; ++i) count += (limit < s[i] && T{} < s[i]) ? 1 : 0;
        return count;
    }

    /// `1 / s` into the zeroed `inverse` for the singular values that are not negligible; returns how many.
    template<class T>
    std::int64_t invert_singular_values(const T* s, std::size_t k, const T& factor, T* inverse) {
        std::int64_t count = 0;
        for (std::size_t j = 0; j < k; ++j) {
            if (static_cast<T>(factor * s[0]) < s[j] && T{} < s[j]) {
                inverse[j] = static_cast<T>(T{1} / s[j]);
                ++count;
            }
        }
        return count;
    }

    /// Adds the squared entries of each column of `count` m x r matrices into the zeroed `out` (count x r).
    template<class T>
    void column_squared_sums(const T* e, std::size_t m, std::size_t r, std::size_t count, T* out) {
        for (std::size_t i = 0; i < count; ++i) {
            for (std::size_t row = 0; row < m; ++row) {
                for (std::size_t c = 0; c < r; ++c) {
                    const T v = e[i * m * r + row * r + c];
                    out[i * r + c] = static_cast<T>(out[i * r + c] + v * v);
                }
            }
        }
    }

    /// Lower triangle with a halved diagonal, in place, of every size x size matrix (Cholesky gradient).
    template<class T>
    void lower_half_diagonal(T* data, std::size_t elements, std::size_t size) {
        for (std::size_t e = 0; e < elements; ++e) {
            const std::size_t i = (e / size) % size, j = e % size;
            if (j > i) data[e] = T{};
            else if (i == j) data[e] = static_cast<T>(data[e] / (T{1} + T{1}));
        }
    }
}
