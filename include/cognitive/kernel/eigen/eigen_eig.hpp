#pragma once

#include <complex>
#include <cstddef>
#include <vector>

#include <cognitive/kernel/eigen/eigen.hpp>
#include <cognitive/kernel/native/linalg_native_eig.hpp>

/**
 * @file eigen_eig.hpp
 * @brief Eigen's `SelfAdjointEigenSolver` and `RealSchur` behind the functions of `native_eig`.
 */

#if COGNITIVE_HAS_EIGEN
#include <Eigen/Eigenvalues>

namespace cognitive::backend {
    struct eigen_eig {
    private:
        template<class T> using dense = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
        template<class T> using rows_first = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

    public:
        template<eigen_scalar T>
        static int eigh(std::size_t n, const T* a, T* w, T* v) {
            const auto N = static_cast<Eigen::Index>(n);
            const Eigen::SelfAdjointEigenSolver<dense<T>> solver(dense<T>(Eigen::Map<const rows_first<T>>(a, N, N)));
            if (solver.info() != Eigen::Success) return 1;
            Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, 1>>(w, N) = solver.eigenvalues();
            Eigen::Map<rows_first<T>>(v, N, N) = solver.eigenvectors();
            return 0;
        }

        template<eigen_scalar T>
        static int schur(std::size_t n, const T* a, T* t, T* z) {
            const auto N = static_cast<Eigen::Index>(n);
            const Eigen::RealSchur<dense<T>> solver(dense<T>(Eigen::Map<const rows_first<T>>(a, N, N)));
            if (solver.info() != Eigen::Success) return 1;
            Eigen::Map<rows_first<T>>(t, N, N) = solver.matrixT();
            Eigen::Map<rows_first<T>>(z, N, N) = solver.matrixU();
            return 0;
        }

        /// Not `Eigen::EigenSolver`: its eigenvectors can be silently wrong for a defective matrix (for example
        /// {{1,1,0},{-1,-1,0},{1,0,-1}}). Eigen does the Schur form, the back substitution is the native one.
        template<eigen_scalar T>
        static int eig(std::size_t n, const T* a, std::complex<T>* w, std::complex<T>* v) {
            std::vector<T> scaled(a, a + n * n), t(n * n), z(n * n);
            const T scale = native_eig::normalize(scaled);
            if (const int info = schur(n, scaled.data(), t.data(), z.data())) return info;
            native_eig::eig_from_schur(n, t.data(), z.data(), scale, w, v);
            return 0;
        }
    };
}
#endif
