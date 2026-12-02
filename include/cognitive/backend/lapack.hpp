#pragma once

#include <concepts>
#include <cstddef>
#include <vector>

#include <cognitive/backend/det_product.hpp>
#include <cognitive/backend/selection.hpp>

/**
 * @file lapack.hpp
 * @brief LAPACK's `getrf` / `getrs` / `gesdd` (`float`, `double`) with the same three functions as
 *        `native_linalg` (see ops/linalg_native.hpp).
 *
 * Only compiled when `COGNITIVE_HAS_LAPACK` is set (`-DCOGNITIVE_USE_LAPACK=ON`). The Fortran symbols
 * (`dgetrf_` ...) are declared here, so no LAPACKE and no header is needed; any LAPACK works (OpenBLAS,
 * MKL, reference LAPACK, ...). Integers are `int` (LP64); define `COGNITIVE_LAPACK_INT` for another width.
 *
 * Tensors are row-major and LAPACK is column-major. A row-major `n x n` matrix read as column-major is its
 * transpose, which is all `det` needs and is solved with `getrs('T')`; the SVD of `A` is built from the SVD
 * of that transpose (`A = V' S U'^T`), so its outputs are written straight into place with no transposing
 * at all. Only the right-hand sides of `solve` are transposed.
 */

#ifndef COGNITIVE_LAPACK_INT
#define COGNITIVE_LAPACK_INT int
#endif

#if COGNITIVE_HAS_LAPACK
extern "C" {
    void dgetrf_(const COGNITIVE_LAPACK_INT* m, const COGNITIVE_LAPACK_INT* n, double* a, const COGNITIVE_LAPACK_INT* lda,
                 COGNITIVE_LAPACK_INT* ipiv, COGNITIVE_LAPACK_INT* info);
    void sgetrf_(const COGNITIVE_LAPACK_INT* m, const COGNITIVE_LAPACK_INT* n, float* a, const COGNITIVE_LAPACK_INT* lda,
                 COGNITIVE_LAPACK_INT* ipiv, COGNITIVE_LAPACK_INT* info);
    void dgetrs_(const char* trans, const COGNITIVE_LAPACK_INT* n, const COGNITIVE_LAPACK_INT* nrhs, const double* a,
                 const COGNITIVE_LAPACK_INT* lda, const COGNITIVE_LAPACK_INT* ipiv, double* b,
                 const COGNITIVE_LAPACK_INT* ldb, COGNITIVE_LAPACK_INT* info);
    void sgetrs_(const char* trans, const COGNITIVE_LAPACK_INT* n, const COGNITIVE_LAPACK_INT* nrhs, const float* a,
                 const COGNITIVE_LAPACK_INT* lda, const COGNITIVE_LAPACK_INT* ipiv, float* b,
                 const COGNITIVE_LAPACK_INT* ldb, COGNITIVE_LAPACK_INT* info);
    void dgesdd_(const char* jobz, const COGNITIVE_LAPACK_INT* m, const COGNITIVE_LAPACK_INT* n, double* a,
                 const COGNITIVE_LAPACK_INT* lda, double* s, double* u, const COGNITIVE_LAPACK_INT* ldu, double* vt,
                 const COGNITIVE_LAPACK_INT* ldvt, double* work, const COGNITIVE_LAPACK_INT* lwork,
                 COGNITIVE_LAPACK_INT* iwork, COGNITIVE_LAPACK_INT* info);
    void sgesdd_(const char* jobz, const COGNITIVE_LAPACK_INT* m, const COGNITIVE_LAPACK_INT* n, float* a,
                 const COGNITIVE_LAPACK_INT* lda, float* s, float* u, const COGNITIVE_LAPACK_INT* ldu, float* vt,
                 const COGNITIVE_LAPACK_INT* ldvt, float* work, const COGNITIVE_LAPACK_INT* lwork,
                 COGNITIVE_LAPACK_INT* iwork, COGNITIVE_LAPACK_INT* info);
}

namespace cognitive::backend {
    template<class T>
    concept lapack_scalar = std::same_as<T, float> || std::same_as<T, double>;

    namespace detail_lapack {
        using integer = COGNITIVE_LAPACK_INT;
        inline void getrf(integer n, double* a, integer* ipiv, integer* info) { dgetrf_(&n, &n, a, &n, ipiv, info); }
        inline void getrf(integer n, float* a, integer* ipiv, integer* info) { sgetrf_(&n, &n, a, &n, ipiv, info); }
        inline void getrs(integer n, integer nrhs, const double* a, const integer* ipiv, double* b, integer* info) {
            dgetrs_("T", &n, &nrhs, a, &n, ipiv, b, &n, info);
        }
        inline void getrs(integer n, integer nrhs, const float* a, const integer* ipiv, float* b, integer* info) {
            sgetrs_("T", &n, &nrhs, a, &n, ipiv, b, &n, info);
        }
        inline void gesdd(integer m, integer n, double* a, double* s, double* u, double* vt, double* work, integer lwork,
                          integer* iwork, integer* info) {
            const integer k = m < n ? m : n;
            dgesdd_("S", &m, &n, a, &m, s, u, &m, vt, &k, work, &lwork, iwork, info);
        }
        inline void gesdd(integer m, integer n, float* a, float* s, float* u, float* vt, float* work, integer lwork,
                          integer* iwork, integer* info) {
            const integer k = m < n ? m : n;
            sgesdd_("S", &m, &n, a, &m, s, u, &m, vt, &k, work, &lwork, iwork, info);
        }
    }

    struct lapack_linalg {
        template<lapack_scalar T>
        static int solve(std::size_t n, std::size_t nrhs, const T* a, const T* b, T* x) {
            using detail_lapack::integer;
            const integer N = static_cast<integer>(n), R = static_cast<integer>(nrhs);
            std::vector<T> lu(a, a + n * n);                       // row-major A = column-major A^T
            std::vector<integer> pivot(n);
            integer info = 0;
            detail_lapack::getrf(N, lu.data(), pivot.data(), &info);
            if (info > 0) return static_cast<int>(info);
            std::vector<T> rhs(n * nrhs);                          // column-major copy of B
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t c = 0; c < nrhs; ++c) rhs[i + c * n] = b[i * nrhs + c];
            }
            detail_lapack::getrs(N, R, lu.data(), pivot.data(), rhs.data(), &info);   // solves (A^T)^T X = B
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t c = 0; c < nrhs; ++c) x[i * nrhs + c] = rhs[i + c * n];
            }
            return 0;
        }

        template<lapack_scalar T>
        static int det(std::size_t n, const T* a, T& out) {
            using detail_lapack::integer;
            std::vector<T> lu(a, a + n * n);                       // det(A^T) = det(A)
            std::vector<integer> pivot(n);
            integer info = 0;
            detail_lapack::getrf(static_cast<integer>(n), lu.data(), pivot.data(), &info);
            if (info > 0) { out = T{}; return 0; }                 // an exactly zero pivot: singular
            scaled_product<T> product;                             // over- and underflow are reported
            for (std::size_t i = 0; i < n; ++i) {
                product.multiply(lu[i * n + i]);
                if (pivot[i] != static_cast<integer>(i) + 1) product.multiply(T{-1});
            }
            return static_cast<int>(product.finish(out));
        }

        template<lapack_scalar T>
        static int svd(std::size_t m, std::size_t n, const T* a, T* u, T* s, T* vh) {
            using detail_lapack::integer;
            const std::size_t k = m < n ? m : n;
            if (k == 0) return 0;
            // The row-major A is the column-major A^T (n x m): its SVD A^T = U' S VT' gives A = VT'^T S U'^T,
            // and VT' / U' already have the memory layout of U (m x k) / Vh (k x n) in row-major.
            std::vector<T> work_a(a, a + m * n);
            std::vector<integer> iwork(8 * k);
            integer info = 0;
            T query{};
            detail_lapack::gesdd(static_cast<integer>(n), static_cast<integer>(m), work_a.data(), s, vh, u, &query, -1,
                                 iwork.data(), &info);
            std::vector<T> work(static_cast<std::size_t>(query) + 1);
            detail_lapack::gesdd(static_cast<integer>(n), static_cast<integer>(m), work_a.data(), s, vh, u, work.data(),
                                 static_cast<integer>(work.size()), iwork.data(), &info);
            return info == 0 ? 0 : 1;
        }
    };
}
#else
namespace cognitive::backend {
    template<class T>
    concept lapack_scalar = std::same_as<T, float> || std::same_as<T, double>;
}
#endif
