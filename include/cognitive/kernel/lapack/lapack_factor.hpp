#pragma once

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <vector>

#include <cognitive/kernel/lapack/lapack_base.hpp>
#include <cognitive/config.hpp>

/**
 * @file lapack_factor.hpp
 * @brief LAPACK's `potrf`, `geqrf` / `orgqr` and `getrf` behind the functions of `native_factor`.
 *
 * Tensors are row-major and LAPACK is column-major, so QR and LU work on a column-major copy.
 */

#if COGNITIVE_HAS_LAPACK
extern "C" {
#define COGNITIVE_DECLARE_FACTOR(P, T)                                                                              \
    void P##potrf_(const char* uplo, const COGNITIVE_LAPACK_INT* n, T* a, const COGNITIVE_LAPACK_INT* lda,         \
                   COGNITIVE_LAPACK_INT* info);                                                                     \
    void P##geqrf_(const COGNITIVE_LAPACK_INT* m, const COGNITIVE_LAPACK_INT* n, T* a,                              \
                   const COGNITIVE_LAPACK_INT* lda, T* tau, T* work, const COGNITIVE_LAPACK_INT* lwork,             \
                   COGNITIVE_LAPACK_INT* info);                                                                     \
    void P##orgqr_(const COGNITIVE_LAPACK_INT* m, const COGNITIVE_LAPACK_INT* n, const COGNITIVE_LAPACK_INT* k,     \
                   T* a, const COGNITIVE_LAPACK_INT* lda, const T* tau, T* work,                                    \
                   const COGNITIVE_LAPACK_INT* lwork, COGNITIVE_LAPACK_INT* info);
    COGNITIVE_DECLARE_FACTOR(s, float)
    COGNITIVE_DECLARE_FACTOR(d, double)
#undef COGNITIVE_DECLARE_FACTOR
    // getrf is declared in lapack.hpp with the same signature; repeated so this header stands alone.
    void dgetrf_(const COGNITIVE_LAPACK_INT* m, const COGNITIVE_LAPACK_INT* n, double* a, const COGNITIVE_LAPACK_INT* lda,
                 COGNITIVE_LAPACK_INT* ipiv, COGNITIVE_LAPACK_INT* info);
    void sgetrf_(const COGNITIVE_LAPACK_INT* m, const COGNITIVE_LAPACK_INT* n, float* a, const COGNITIVE_LAPACK_INT* lda,
                 COGNITIVE_LAPACK_INT* ipiv, COGNITIVE_LAPACK_INT* info);
}

namespace cognitive::backend {
    struct lapack_factor {
        template<lapack_scalar T>
        static int cholesky(std::size_t n, const T* a, T* l) {
            // The column-major upper triangle of the buffer is the row-major lower one: U^T U = A gives L = U^T.
            std::copy(a, a + n * n, l);
            const auto N = static_cast<COGNITIVE_LAPACK_INT>(n);
            COGNITIVE_LAPACK_INT info = 0;
            if constexpr (std::same_as<T, float>) spotrf_("U", &N, l, &N, &info);
            else dpotrf_("U", &N, l, &N, &info);
            if (info != 0) return static_cast<int>(info);
            for (std::size_t i = 0; i < n; ++i) std::fill(l + i * n + i + 1, l + (i + 1) * n, T{});
            return 0;
        }

        template<lapack_scalar T>
        static int qr(std::size_t m, std::size_t n, const T* a, T* q, T* r) {
            using integer = COGNITIVE_LAPACK_INT;
            const std::size_t k = std::min(m, n);
            const integer M = static_cast<integer>(m), N = static_cast<integer>(n), K = static_cast<integer>(k);
            std::vector<T> w(m * n), tau(k);
            for (std::size_t i = 0; i < m; ++i) {
                for (std::size_t j = 0; j < n; ++j) w[i + j * m] = a[i * n + j];
            }
            integer info = 0, query_size = -1;
            T query_a{}, query_b{};
            if constexpr (std::same_as<T, float>) {
                sgeqrf_(&M, &N, w.data(), &M, tau.data(), &query_a, &query_size, &info);
                sorgqr_(&M, &K, &K, w.data(), &M, tau.data(), &query_b, &query_size, &info);
            } else {
                dgeqrf_(&M, &N, w.data(), &M, tau.data(), &query_a, &query_size, &info);
                dorgqr_(&M, &K, &K, w.data(), &M, tau.data(), &query_b, &query_size, &info);
            }
            std::vector<T> work(static_cast<std::size_t>(std::max(query_a, query_b)) + 1);
            const integer lwork = static_cast<integer>(work.size());
            if constexpr (std::same_as<T, float>) sgeqrf_(&M, &N, w.data(), &M, tau.data(), work.data(), &lwork, &info);
            else dgeqrf_(&M, &N, w.data(), &M, tau.data(), work.data(), &lwork, &info);
            if (info != 0) return 1;
            for (std::size_t i = 0; i < k; ++i) {
                for (std::size_t j = 0; j < n; ++j) r[i * n + j] = j >= i ? w[i + j * m] : T{};
            }
            if constexpr (std::same_as<T, float>) sorgqr_(&M, &K, &K, w.data(), &M, tau.data(), work.data(), &lwork, &info);
            else dorgqr_(&M, &K, &K, w.data(), &M, tau.data(), work.data(), &lwork, &info);
            if (info != 0) return 1;
            for (std::size_t i = 0; i < m; ++i) {
                for (std::size_t j = 0; j < k; ++j) q[i * k + j] = w[i + j * m];
            }
            return 0;
        }

        template<lapack_scalar T>
        static int lu(std::size_t m, std::size_t n, const T* a, T* p, T* l, T* u) {
            using integer = COGNITIVE_LAPACK_INT;
            const std::size_t k = std::min(m, n);
            const integer M = static_cast<integer>(m), N = static_cast<integer>(n);
            std::vector<T> w(m * n);
            for (std::size_t i = 0; i < m; ++i) {
                for (std::size_t j = 0; j < n; ++j) w[i + j * m] = a[i * n + j];
            }
            std::vector<integer> pivot(k);
            integer info = 0;
            if constexpr (std::same_as<T, float>) sgetrf_(&M, &N, w.data(), &M, pivot.data(), &info);
            else dgetrf_(&M, &N, w.data(), &M, pivot.data(), &info);
            if (info < 0) return 1;                        // info > 0 (a singular u) is a valid factorisation
            std::vector<std::size_t> row(m);
            std::iota(row.begin(), row.end(), std::size_t{0});
            for (std::size_t i = 0; i < k; ++i) std::swap(row[i], row[static_cast<std::size_t>(pivot[i]) - 1]);
            std::fill(p, p + m * m, T{});
            for (std::size_t i = 0; i < m; ++i) p[row[i] * m + i] = T{1};
            for (std::size_t i = 0; i < m; ++i) {
                for (std::size_t c = 0; c < k; ++c) l[i * k + c] = i > c ? w[i + c * m] : (i == c ? T{1} : T{});
            }
            for (std::size_t i = 0; i < k; ++i) {
                for (std::size_t c = 0; c < n; ++c) u[i * n + c] = c >= i ? w[i + c * m] : T{};
            }
            return 0;
        }
    };
}
#endif
