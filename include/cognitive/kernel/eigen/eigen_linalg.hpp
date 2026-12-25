#pragma once

#include <cstddef>
#include <vector>

#include <cognitive/kernel/native/det_product.hpp>
#include <cognitive/kernel/eigen/eigen.hpp>
#include <cognitive/kernel/eigen/eigen_eig.hpp>
#include <cognitive/kernel/eigen/eigen_factor.hpp>
#include <cognitive/backend/selection.hpp>

#if COGNITIVE_HAS_EIGEN
#include <Eigen/LU>
#include <Eigen/SVD>
#endif

/**
 * @file eigen_linalg.hpp
 * @brief Eigen's solve / det / svd (`float`, `double`) with the same three functions as `native_linalg`
 *        (see kernel/native/linalg_native.hpp): `PartialPivLU` for solve and det, `BDCSVD` for the reduced SVD.
 *
 * Eigen works on column-major copies here, so the row-major tensors are copied in and out (an
 * `O(n^2)` cost next to the `O(n^3)` work). A matrix with an exactly zero pivot is reported as singular,
 * the same rule every backend uses.
 *
 * What Eigen itself can report is passed on: an SVD that `info()` calls failed (Eigen 3.4 and later; 3.3 has
 * no `info()` on the SVD classes) is a non-zero return. NaN / Inf in the input and a non-finite result are
 * checked once for every backend in ops/linalg.hpp, not here.
 */

#if COGNITIVE_HAS_EIGEN
namespace cognitive::backend {
    struct eigen_linalg : eigen_factor, eigen_eig {
        template<eigen_scalar T> using matrix = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
        template<eigen_scalar T> using row_major = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

        template<eigen_scalar T>
        static int solve(std::size_t n, std::size_t nrhs, const T* a, const T* b, T* x) {
            if (n == 0 || nrhs == 0) return 0;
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
        static int det(std::size_t n, const T* a, T& out) {
            if (n == 0) { out = T{1}; return 0; }                  // the empty product
            const Eigen::Index N = static_cast<Eigen::Index>(n);
            const matrix<T> A = Eigen::Map<const row_major<T>>(a, N, N);
            const Eigen::PartialPivLU<matrix<T>> lu(A);
            scaled_product<T> product;                             // over- and underflow are reported
            product.multiply(static_cast<T>(permutation_sign(lu.permutationP().indices())));
            const auto pivots = lu.matrixLU().diagonal();
            for (Eigen::Index i = 0; i < N; ++i) product.multiply(pivots[i]);
            return static_cast<int>(product.finish(out));
        }

        template<eigen_scalar T>
        static int svd(std::size_t m, std::size_t n, const T* a, T* u, T* s, T* vh) {
            const Eigen::Index M = static_cast<Eigen::Index>(m), N = static_cast<Eigen::Index>(n);
            const Eigen::Index K = M < N ? M : N;
            if (K == 0) return 0;
            const matrix<T> A = Eigen::Map<const row_major<T>>(a, M, N);
            const Eigen::BDCSVD<matrix<T>> svd(A, Eigen::ComputeThinU | Eigen::ComputeThinV);
#if EIGEN_VERSION_AT_LEAST(3, 4, 0)
            if (svd.info() != Eigen::Success) return 1;
#endif
            Eigen::Map<row_major<T>>(u, M, K) = svd.matrixU();
            Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, 1>>(s, K) = svd.singularValues();
            Eigen::Map<row_major<T>>(vh, K, N) = svd.matrixV().transpose();
            return 0;
        }

    private:
        /// +1 for an even permutation, -1 for an odd one (n minus the number of cycles decides).
        template<class Indices>
        static int permutation_sign(const Indices& indices) {
            const std::size_t n = static_cast<std::size_t>(indices.size());
            std::vector<char> seen(n, 0);
            std::size_t cycles = 0;
            for (std::size_t i = 0; i < n; ++i) {
                if (seen[i]) continue;
                ++cycles;
                for (std::size_t j = i; !seen[j]; j = static_cast<std::size_t>(indices[static_cast<Eigen::Index>(j)])) seen[j] = 1;
            }
            return (n - cycles) % 2 == 0 ? 1 : -1;
        }
    };
}
#endif
