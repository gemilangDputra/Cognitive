#pragma once

#include <algorithm>
#include <climits>
#include <concepts>
#include <cstddef>
#include <optional>
#include <utility>

#include <cognitive/backend/selection.hpp>
#include <cognitive/geometry/iterate.hpp>
#include <cognitive/geometry/matmul_plan.hpp>

/**
 * @file blas.hpp
 * @brief The BLAS backend (float and double, via CBLAS).
 *
 * Only compiled when `COGNITIVE_HAS_BLAS` is set. It never copies: BLAS
 * accepts a matrix that is row-major or column-major with a leading
 * dimension, so a plain tensor, a transpose, or a row/column slice maps
 * directly onto it. Anything else (a stride-0 broadcast, an interleaved
 * view) is reported as "not usable" and the caller picks another kernel.
 *
 * Routine chosen per product (the shape decides, not the caller):
 *   - `1 x K` . `K x 1`          `dot`
 *   - `M x K` . `K x 1`          `gemv`  (matrix times column vector)
 *   - `1 x K` . `K x N`          `gemv`  (row vector times matrix, transposed)
 *   - everything else            `gemm`
 *   - batch of matrices . one shared matrix: the batches are merged into ONE
 *     `gemm` with `batch * M` rows when the rows are evenly spaced.
 * In-place `+= -=` use `axpy`, `*= /=` by a scalar use `scal`.
 *
 * Header selection: define `COGNITIVE_CBLAS_HEADER` (e.g. `<mkl_cblas.h>`)
 * to override; otherwise `cblas.h`, `openblas/cblas.h`, `mkl_cblas.h` or
 * Apple's Accelerate are tried in that order. Builds that prefix the CBLAS
 * symbols (e.g. `scipy_cblas_dgemm`) set `COGNITIVE_CBLAS_PREFIX=scipy_`.
 */

#if COGNITIVE_HAS_BLAS
#if defined(COGNITIVE_CBLAS_HEADER)
#include COGNITIVE_CBLAS_HEADER
#elif __has_include(<cblas.h>)
#include <cblas.h>
#elif __has_include(<openblas/cblas.h>)
#include <openblas/cblas.h>
#elif __has_include(<mkl_cblas.h>)
#include <mkl_cblas.h>
#elif __has_include(<Accelerate/Accelerate.h>)
#include <Accelerate/Accelerate.h>
#else
#error "COGNITIVE_USE_BLAS is on but no CBLAS header was found; define COGNITIVE_CBLAS_HEADER"
#endif
#endif

#ifndef COGNITIVE_CBLAS_PREFIX
#define COGNITIVE_CBLAS_PREFIX
#endif
#define COGNITIVE_CBLAS_CAT_(a, b) a##b
#define COGNITIVE_CBLAS_CAT(a, b) COGNITIVE_CBLAS_CAT_(a, b)
#define COGNITIVE_CBLAS_FN(name) COGNITIVE_CBLAS_CAT(COGNITIVE_CBLAS_PREFIX, name)

namespace cognitive::backend {
    template<typename T>
    concept blas_scalar = std::same_as<T, float> || std::same_as<T, double>;

    /// How one matrix is handed to `gemm`: as stored, or transposed, with this leading dimension.
    struct blas_operand {
        bool transposed;
        int ld;
    };

    /**
     * @brief Maps a `rows x cols` matrix with element strides (`rs`, `cs`) onto BLAS.
     *
     * Row-major, element (i, j) at `i*ld + j`: needs unit column stride and
     * `ld >= cols`. Column-major (the matrix is the transpose of a row-major
     * `cols x rows` one), element at `j*ld + i`: needs unit row stride and
     * `ld >= rows`. A dimension of size <= 1 has no stride to speak of.
     */
    inline std::optional<blas_operand> describe_operand(std::size_t rows, std::size_t cols,
                                                        std::size_t rs, std::size_t cs) noexcept {
        const auto fits = [](std::size_t v) { return v <= static_cast<std::size_t>(INT_MAX); };
        const std::size_t min_ld_row = std::max<std::size_t>(cols, 1);
        const std::size_t min_ld_col = std::max<std::size_t>(rows, 1);
        if (!fits(rows) || !fits(cols) || !fits(rs) || !fits(cs)) return std::nullopt;

        if (rows * cols <= 1) return blas_operand{false, 1};
        if ((cs == 1 || cols == 1) && (rows == 1 || rs >= min_ld_row)) {
            return blas_operand{false, static_cast<int>(rows == 1 ? min_ld_row : rs)};
        }
        if ((rs == 1 || rows == 1) && (cols == 1 || cs >= min_ld_col)) {
            return blas_operand{true, static_cast<int>(cols == 1 ? min_ld_col : cs)};
        }
        return std::nullopt;
    }

    /// Why BLAS cannot take a call (for `backend_unsupported` reports).
    inline constexpr const char* blas_layout_reason = "an operand layout BLAS cannot address (stride 0 or interleaved)";

#if COGNITIVE_HAS_BLAS
    namespace detail_blas {
        // Typed wrappers (the CBLAS names differ per element type).
        inline void gemm(CBLAS_TRANSPOSE ta, CBLAS_TRANSPOSE tb, int m, int n, int k, const float* a, int lda,
                         const float* b, int ldb, float* c, int ldc) {
            COGNITIVE_CBLAS_FN(cblas_sgemm)(CblasRowMajor, ta, tb, m, n, k, 1.0f, a, lda, b, ldb, 0.0f, c, ldc);
        }
        inline void gemm(CBLAS_TRANSPOSE ta, CBLAS_TRANSPOSE tb, int m, int n, int k, const double* a, int lda,
                         const double* b, int ldb, double* c, int ldc) {
            COGNITIVE_CBLAS_FN(cblas_dgemm)(CblasRowMajor, ta, tb, m, n, k, 1.0, a, lda, b, ldb, 0.0, c, ldc);
        }
        /// y = op(A) x, A stored row-major `rows x cols`.
        inline void gemv(CBLAS_TRANSPOSE t, int rows, int cols, const float* a, int lda, const float* x, int incx,
                         float* y, int incy) {
            COGNITIVE_CBLAS_FN(cblas_sgemv)(CblasRowMajor, t, rows, cols, 1.0f, a, lda, x, incx, 0.0f, y, incy);
        }
        inline void gemv(CBLAS_TRANSPOSE t, int rows, int cols, const double* a, int lda, const double* x, int incx,
                         double* y, int incy) {
            COGNITIVE_CBLAS_FN(cblas_dgemv)(CblasRowMajor, t, rows, cols, 1.0, a, lda, x, incx, 0.0, y, incy);
        }
        inline float dot(int n, const float* x, int incx, const float* y, int incy) {
            return COGNITIVE_CBLAS_FN(cblas_sdot)(n, x, incx, y, incy);
        }
        inline double dot(int n, const double* x, int incx, const double* y, int incy) {
            return COGNITIVE_CBLAS_FN(cblas_ddot)(n, x, incx, y, incy);
        }
        inline void axpy(int n, float alpha, const float* x, int incx, float* y, int incy) {
            COGNITIVE_CBLAS_FN(cblas_saxpy)(n, alpha, x, incx, y, incy);
        }
        inline void axpy(int n, double alpha, const double* x, int incx, double* y, int incy) {
            COGNITIVE_CBLAS_FN(cblas_daxpy)(n, alpha, x, incx, y, incy);
        }
        inline void scal(int n, float alpha, float* x, int incx) { COGNITIVE_CBLAS_FN(cblas_sscal)(n, alpha, x, incx); }
        inline void scal(int n, double alpha, double* x, int incx) { COGNITIVE_CBLAS_FN(cblas_dscal)(n, alpha, x, incx); }
        inline void copy(int n, const float* x, int incx, float* y, int incy) {
            COGNITIVE_CBLAS_FN(cblas_scopy)(n, x, incx, y, incy);
        }
        inline void copy(int n, const double* x, int incx, double* y, int incy) {
            COGNITIVE_CBLAS_FN(cblas_dcopy)(n, x, incx, y, incy);
        }

        inline bool fits_int(std::size_t v) noexcept { return v <= static_cast<std::size_t>(INT_MAX); }

        /// A vector stride as a BLAS increment: positive, or anything when there is a single element.
        inline std::optional<int> increment(std::size_t length, std::size_t stride) noexcept {
            if (length <= 1) return 1;
            if (stride == 0 || !fits_int(stride)) return std::nullopt;
            return static_cast<int>(stride);
        }

        /// Row-spacing of `batch x M` rows seen as one matrix, if the rows are evenly spaced
        /// (so a batch times one shared matrix is a single gemm). Returns {rows, spacing}.
        inline std::optional<std::pair<std::size_t, std::size_t>> merged_rows(const detail::matmul_plan& p) noexcept {
            std::size_t rows = p.M;
            std::size_t spacing = p.M > 1 ? p.a_row : 0;
            for (std::size_t i = p.batch.size(); i-- > 0;) {
                if (p.batch[i] == 1) continue;
                if (p.b_batch_stride[i] != 0) return std::nullopt;   // b differs per batch
                if (rows == 1) {
                    spacing = p.a_batch_stride[i];
                } else if (p.a_batch_stride[i] != spacing * rows) {
                    return std::nullopt;
                }
                rows *= p.batch[i];
            }
            if (rows == 1) spacing = std::max<std::size_t>(p.K, 1);
            return std::make_pair(rows, spacing);
        }
    }

    /**
     * @brief Runs the whole product with the best BLAS routine.
     * @return false (and does nothing) if BLAS cannot take these operands.
     */
    template<blas_scalar T>
    bool matmul_batches(const detail::matmul_plan& p, const T* a, const T* b, T* out) {
        using namespace detail_blas;
        if (p.K == 0) return false;   // empty inner dimension: native writes the zeros
        if (!fits_int(p.M) || !fits_int(p.N) || !fits_int(p.K)) return false;
        const int n = static_cast<int>(p.N), k = static_cast<int>(p.K);

        // Several batches times one matrix: a single big gemm.
        if (!p.batch.empty() && p.N > 1) {
            if (const auto merged = merged_rows(p); merged && merged->first > p.M) {
                const auto [rows, spacing] = *merged;
                const auto oa = describe_operand(rows, p.K, spacing, p.a_col);
                const auto ob = describe_operand(p.K, p.N, p.b_row, p.b_col);
                if (oa && !oa->transposed && ob && fits_int(rows)) {
                    gemm(CblasNoTrans, ob->transposed ? CblasTrans : CblasNoTrans, static_cast<int>(rows), n, k, a,
                         oa->ld, b, ob->ld, out, n);
                    return true;
                }
            }
        }

        enum class routine { dot, gemv_a, gemv_b, gemm } what = routine::gemm;
        std::optional<blas_operand> oa, ob;
        std::optional<int> inc_a, inc_b;   // vector increments (dot / gemv)
        if (p.M == 1 && p.N == 1) {
            inc_a = increment(p.K, p.a_col);
            inc_b = increment(p.K, p.b_row);
            if (!inc_a || !inc_b) return false;
            what = routine::dot;
        } else if (p.N == 1) {                       // A (M x K) . column vector
            oa = describe_operand(p.M, p.K, p.a_row, p.a_col);
            inc_b = increment(p.K, p.b_row);
            if (!oa || !inc_b) return false;
            what = routine::gemv_a;
        } else if (p.M == 1) {                       // row vector . B (K x N)
            ob = describe_operand(p.K, p.N, p.b_row, p.b_col);
            inc_a = increment(p.K, p.a_col);
            if (!ob || !inc_a) return false;
            what = routine::gemv_b;
        } else {
            oa = describe_operand(p.M, p.K, p.a_row, p.a_col);
            ob = describe_operand(p.K, p.N, p.b_row, p.b_col);
            if (!oa || !ob) return false;
        }
        const int m = static_cast<int>(p.M);

        detail::for_each_offset(p.batch,
            [&](std::size_t ba, std::size_t bb, std::size_t bo) {
                const T* pa = a + ba;
                const T* pb = b + bb;
                T* pc = out + bo;
                switch (what) {
                    case routine::dot:
                        *pc = dot(k, pa, *inc_a, pb, *inc_b);
                        break;
                    case routine::gemv_a:
                        // y(M) = A x; a transposed operand is stored as K x M row-major.
                        if (oa->transposed) gemv(CblasTrans, k, m, pa, oa->ld, pb, *inc_b, pc, 1);
                        else                gemv(CblasNoTrans, m, k, pa, oa->ld, pb, *inc_b, pc, 1);
                        break;
                    case routine::gemv_b:
                        // y(N) = B^T x; a transposed operand is stored as N x K row-major.
                        if (ob->transposed) gemv(CblasNoTrans, n, k, pb, ob->ld, pa, *inc_a, pc, 1);
                        else                gemv(CblasTrans, k, n, pb, ob->ld, pa, *inc_a, pc, 1);
                        break;
                    case routine::gemm:
                        gemm(oa->transposed ? CblasTrans : CblasNoTrans, ob->transposed ? CblasTrans : CblasNoTrans,
                             m, n, k, pa, oa->ld, pb, ob->ld, pc, n);
                        break;
                }
            },
            detail::operand{&p.a_batch_stride, 0}, detail::operand{&p.b_batch_stride, 0},
            detail::operand{&p.out_batch_stride, 0});
        return true;
    }

    /// `y += alpha * x` over `n` packed elements.
    template<blas_scalar T>
    bool axpy(std::size_t n, T alpha, const T* x, T* y) {
        if (!detail_blas::fits_int(n)) return false;
        detail_blas::axpy(static_cast<int>(n), alpha, x, 1, y, 1);
        return true;
    }

    /// `x *= alpha` over `n` packed elements.
    template<blas_scalar T>
    bool scal(std::size_t n, T alpha, T* x) {
        if (!detail_blas::fits_int(n)) return false;
        detail_blas::scal(static_cast<int>(n), alpha, x, 1);
        return true;
    }

    /// `y = x` over `n` packed elements.
    template<blas_scalar T>
    bool copy(std::size_t n, const T* x, T* y) {
        if (!detail_blas::fits_int(n)) return false;
        detail_blas::copy(static_cast<int>(n), x, 1, y, 1);
        return true;
    }
#endif
}
