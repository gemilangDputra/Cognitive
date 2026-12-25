#pragma once

#include <algorithm>
#include <complex>
#include <cstddef>
#include <vector>

#include <cognitive/kernel/lapack/lapack_base.hpp>
#include <cognitive/config.hpp>

/**
 * @file lapack_eig.hpp
 * @brief LAPACK's `syevd`, `gees` and `geev` behind the functions of `native_eig`.
 */

#if COGNITIVE_HAS_LAPACK
extern "C" {
#define COGNITIVE_DECLARE_EIG(P, T)                                                                                  \
    void P##syevd_(const char* jobz, const char* uplo, const COGNITIVE_LAPACK_INT* n, T* a,                          \
                   const COGNITIVE_LAPACK_INT* lda, T* w, T* work, const COGNITIVE_LAPACK_INT* lwork,                \
                   COGNITIVE_LAPACK_INT* iwork, const COGNITIVE_LAPACK_INT* liwork, COGNITIVE_LAPACK_INT* info);     \
    void P##gees_(const char* jobvs, const char* sort, COGNITIVE_LAPACK_INT (*select)(const T*, const T*),           \
                  const COGNITIVE_LAPACK_INT* n, T* a, const COGNITIVE_LAPACK_INT* lda, COGNITIVE_LAPACK_INT* sdim,  \
                  T* wr, T* wi, T* vs, const COGNITIVE_LAPACK_INT* ldvs, T* work,                                    \
                  const COGNITIVE_LAPACK_INT* lwork, COGNITIVE_LAPACK_INT* bwork, COGNITIVE_LAPACK_INT* info);       \
    void P##geev_(const char* jobvl, const char* jobvr, const COGNITIVE_LAPACK_INT* n, T* a,                         \
                  const COGNITIVE_LAPACK_INT* lda, T* wr, T* wi, T* vl, const COGNITIVE_LAPACK_INT* ldvl, T* vr,     \
                  const COGNITIVE_LAPACK_INT* ldvr, T* work, const COGNITIVE_LAPACK_INT* lwork,                      \
                  COGNITIVE_LAPACK_INT* info);
    COGNITIVE_DECLARE_EIG(s, float)
    COGNITIVE_DECLARE_EIG(d, double)
#undef COGNITIVE_DECLARE_EIG
}

namespace cognitive::backend {
    struct lapack_eig {
        template<lapack_scalar T>
        static int eigh(std::size_t n, const T* a, T* w, T* v) {
            using integer = COGNITIVE_LAPACK_INT;
            const integer N = static_cast<integer>(n), query_size = -1;
            std::vector<T> z(a, a + n * n);                // symmetric: the layout does not matter for the input
            integer info = 0, iquery = 0;
            T query{};
            const auto run = [&](T* work, integer lwork, integer* iwork, integer liwork) {
                if constexpr (std::same_as<T, float>) ssyevd_("V", "L", &N, z.data(), &N, w, work, &lwork, iwork, &liwork, &info);
                else dsyevd_("V", "L", &N, z.data(), &N, w, work, &lwork, iwork, &liwork, &info);
            };
            run(&query, query_size, &iquery, query_size);
            std::vector<T> work(static_cast<std::size_t>(query) + 1);
            std::vector<integer> iwork(static_cast<std::size_t>(iquery) + 1);
            run(work.data(), static_cast<integer>(work.size()), iwork.data(), static_cast<integer>(iwork.size()));
            if (info != 0) return 1;
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t j = 0; j < n; ++j) v[i * n + j] = z[i + j * n];
            }
            return 0;
        }

        template<lapack_scalar T>
        static int schur(std::size_t n, const T* a, T* t, T* z) {
            using integer = COGNITIVE_LAPACK_INT;
            const integer N = static_cast<integer>(n), query_size = -1;
            std::vector<T> h(n * n), vs(n * n), wr(n), wi(n);
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t j = 0; j < n; ++j) h[i + j * n] = a[i * n + j];
            }
            integer info = 0, sdim = 0;
            T query{};
            const auto run = [&](T* work, integer lwork) {
                if constexpr (std::same_as<T, float>) {
                    sgees_("V", "N", nullptr, &N, h.data(), &N, &sdim, wr.data(), wi.data(), vs.data(), &N, work, &lwork, nullptr, &info);
                } else {
                    dgees_("V", "N", nullptr, &N, h.data(), &N, &sdim, wr.data(), wi.data(), vs.data(), &N, work, &lwork, nullptr, &info);
                }
            };
            run(&query, query_size);
            std::vector<T> work(static_cast<std::size_t>(query) + 1);
            run(work.data(), static_cast<integer>(work.size()));
            if (info != 0) return 1;
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t j = 0; j < n; ++j) {
                    t[i * n + j] = h[i + j * n];
                    z[i * n + j] = vs[i + j * n];
                }
            }
            return 0;
        }

        template<lapack_scalar T>
        static int eig(std::size_t n, const T* a, std::complex<T>* w, std::complex<T>* v) {
            using integer = COGNITIVE_LAPACK_INT;
            const integer N = static_cast<integer>(n), one = 1, query_size = -1;
            std::vector<T> h(n * n), vr(n * n), wr(n), wi(n);
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t j = 0; j < n; ++j) h[i + j * n] = a[i * n + j];
            }
            integer info = 0;
            T query{}, unused{};
            const auto run = [&](T* work, integer lwork) {
                if constexpr (std::same_as<T, float>) {
                    sgeev_("N", "V", &N, h.data(), &N, wr.data(), wi.data(), &unused, &one, vr.data(), &N, work, &lwork, &info);
                } else {
                    dgeev_("N", "V", &N, h.data(), &N, wr.data(), wi.data(), &unused, &one, vr.data(), &N, work, &lwork, &info);
                }
            };
            run(&query, query_size);
            std::vector<T> work(static_cast<std::size_t>(query) + 1);
            run(work.data(), static_cast<integer>(work.size()));
            if (info != 0) return 1;
            // A complex pair j, j+1 is stored as its real and imaginary parts in two real columns.
            for (std::size_t j = 0; j < n; ++j) {
                w[j] = {wr[j], wi[j]};
                if (wi[j] == T{}) {
                    for (std::size_t i = 0; i < n; ++i) v[i * n + j] = vr[i + j * n];
                } else {
                    w[j + 1] = {wr[j + 1], wi[j + 1]};
                    for (std::size_t i = 0; i < n; ++i) {
                        v[i * n + j] = {vr[i + j * n], vr[i + (j + 1) * n]};
                        v[i * n + j + 1] = std::conj(v[i * n + j]);
                    }
                    ++j;
                }
            }
            return 0;
        }
    };
}
#endif
