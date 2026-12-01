#pragma once

#include <cstddef>

#include <cognitive/backend/eigen.hpp>
#include <cognitive/backend/selection.hpp>

#if COGNITIVE_HAS_EIGEN
#include <Eigen/LU>
#include <Eigen/SVD>
#endif

/**
 * @file eigen_linalg.hpp
 * @brief Eigen's solve / det / svd (`float`, `double`) with the same three functions as `native_linalg`
 *        (see ops/linalg_native.hpp): `PartialPivLU` for solve and det, `BDCSVD` for the reduced SVD.
 *
 * Eigen works on column-major copies here, so the row-major tensors are copied in and out (an
 * `O(n^2)` cost next to the `O(n^3)` work). A matrix with an exactly zero pivot is reported as singular,
 * the same rule every backend uses.
 */

#if COGNITIVE_HAS_EIGEN
namespace cognitive::backend {
    struct eigen_linalg {
        template<eigen_scalar T> using matrix = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
        template<eigen_scalar T> using row_major = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

        template<eigen_scalar T>
        static int solve(std::size_t n, std::size_t nrhs, const T* a, const T* b, T* x) {
            const Eigen::Index N = static_cast<Eigen::Index>(n), R = static_cast<Eigen::Index>(nrhs);
            const matrix<T> A = Eigen::Map<const row_major<T>>(a, N, N);
            const matrix<T> B = Eigen::Map<const row_major<T>>(b, N, R);
            const Eigen::PartialPivLU<matrix<T>> lu(A);
            const auto pivots = lu.matrixLU().diagonal();
            for (Eigen::Index i = 0; i < N; ++i) {
                if (pivots[i] == T{}) return static_cast<int>(i) + 1;
            }
            Eigen::Map<row_major<T>>(x, N, R) = lu.solve(B);
            return 0;
        }

        template<eigen_scalar T>
        static T det(std::size_t n, const T* a) {
            const Eigen::Index N = static_cast<Eigen::Index>(n);
            const matrix<T> A = Eigen::Map<const row_major<T>>(a, N, N);
            return Eigen::PartialPivLU<matrix<T>>(A).determinant();
        }

        template<eigen_scalar T>
        static int svd(std::size_t m, std::size_t n, const T* a, T* u, T* s, T* vh) {
            const Eigen::Index M = static_cast<Eigen::Index>(m), N = static_cast<Eigen::Index>(n);
            const Eigen::Index K = M < N ? M : N;
            if (K == 0) return 0;
            const matrix<T> A = Eigen::Map<const row_major<T>>(a, M, N);
            const Eigen::BDCSVD<matrix<T>> svd(A, Eigen::ComputeThinU | Eigen::ComputeThinV);
            Eigen::Map<row_major<T>>(u, M, K) = svd.matrixU();
            Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, 1>>(s, K) = svd.singularValues();
            Eigen::Map<row_major<T>>(vh, K, N) = svd.matrixV().transpose();
            return 0;
        }
    };
}
#endif
