#pragma once

#include <algorithm>
#include <cstddef>

#include <cognitive/kernel/eigen/eigen.hpp>

/**
 * @file eigen_factor.hpp
 * @brief Eigen's `LLT`, `HouseholderQR` and `PartialPivLU` behind the functions of `native_factor`.
 */

#if COGNITIVE_HAS_EIGEN
#include <Eigen/Cholesky>
#include <Eigen/LU>
#include <Eigen/QR>

namespace cognitive::backend {
    struct eigen_factor {
    private:
        template<class T> using dense = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
        template<class T> using rows_first = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

    public:
        /// Eigen does not say which pivot failed, so a matrix that is not positive definite returns 1.
        template<eigen_scalar T>
        static int cholesky(std::size_t n, const T* a, T* l) {
            const auto N = static_cast<Eigen::Index>(n);
            const Eigen::LLT<dense<T>> llt(dense<T>(Eigen::Map<const rows_first<T>>(a, N, N)));
            if (llt.info() != Eigen::Success) return 1;
            Eigen::Map<rows_first<T>>(l, N, N) = dense<T>(llt.matrixL());
            return 0;
        }

        template<eigen_scalar T>
        static int qr(std::size_t m, std::size_t n, const T* a, T* q, T* r) {
            const auto M = static_cast<Eigen::Index>(m), N = static_cast<Eigen::Index>(n);
            const Eigen::Index K = std::min(M, N);
            const Eigen::HouseholderQR<dense<T>> factor(dense<T>(Eigen::Map<const rows_first<T>>(a, M, N)));
            Eigen::Map<rows_first<T>>(q, M, K) = factor.householderQ() * dense<T>::Identity(M, K);
            Eigen::Map<rows_first<T>>(r, K, N) =
                dense<T>(factor.matrixQR().topRows(K).template triangularView<Eigen::Upper>());
            return 0;
        }

        /// `PartialPivLU` takes square matrices only, so a rectangular one is padded with zeros: elimination in
        /// the zero part changes nothing, and the leading blocks are the factors of the original matrix.
        template<eigen_scalar T>
        static int lu(std::size_t m, std::size_t n, const T* a, T* p, T* l, T* u) {
            const auto M = static_cast<Eigen::Index>(m), N = static_cast<Eigen::Index>(n);
            const Eigen::Index K = std::min(M, N), S = std::max(M, N);
            dense<T> padded = dense<T>::Zero(S, S);
            padded.topLeftCorner(M, N) = Eigen::Map<const rows_first<T>>(a, M, N);
            const Eigen::PartialPivLU<dense<T>> factor(padded);
            const dense<T>& lu = factor.matrixLU();
            const auto& where = factor.permutationP().indices();   // row i of a is row where(i) of l u
            std::fill(p, p + m * m, T{});
            for (Eigen::Index i = 0; i < M; ++i) p[i * M + where(i)] = T{1};
            for (Eigen::Index i = 0; i < M; ++i) {
                for (Eigen::Index c = 0; c < K; ++c) l[i * K + c] = i > c ? lu(i, c) : (i == c ? T{1} : T{});
            }
            for (Eigen::Index i = 0; i < K; ++i) {
                for (Eigen::Index c = 0; c < N; ++c) u[i * N + c] = c >= i ? lu(i, c) : T{};
            }
            return 0;
        }
    };
}
#endif
