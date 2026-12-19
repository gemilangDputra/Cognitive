#pragma once

#include <atomic>
#include <cstddef>

#include <cognitive/backend/tags.hpp>
#include <cognitive/config.hpp>

/**
 * @file selection.hpp
 * @brief Run-time switches for the `automatic` backend, and a record of what ran.
 *
 * The native kernels are the default and always exist. BLAS, oneDNN and Eigen are
 * accelerators: compiled in only when CMake enabled them, and switchable at
 * run time, e.g. to compare results or timings:
 *
 * @code
 *   cognitive::backend::enable_blas(false);     // automatic no longer picks BLAS
 *   cognitive::backend::enable_onednn(false);   // ... nor oneDNN
 *   cognitive::backend::enable_eigen(false);    // ... nor Eigen
 *   cognitive::backend::enable_lapack(false);   // ... nor LAPACK (solve, inv, det, svd)
 * @endcode
 *
 * The switches only steer `backend::automatic`. Naming a backend explicitly
 * (`matmul<backend::blas>(a, b)`) ignores them.
 */

namespace cognitive::backend {
    inline std::atomic<bool>& blas_switch() noexcept {
        static std::atomic<bool> on{true};
        return on;
    }
    inline std::atomic<bool>& onednn_switch() noexcept {
        static std::atomic<bool> on{true};
        return on;
    }

    inline std::atomic<bool>& eigen_switch() noexcept {
        static std::atomic<bool> on{true};
        return on;
    }

    inline std::atomic<bool>& lapack_switch() noexcept {
        static std::atomic<bool> on{true};
        return on;
    }

    /// True when BLAS is compiled in and not switched off.
    inline bool blas_enabled() noexcept { return config::has_blas && blas_switch().load(std::memory_order_relaxed); }
    /// True when oneDNN is compiled in and not switched off.
    inline bool onednn_enabled() noexcept { return config::has_onednn && onednn_switch().load(std::memory_order_relaxed); }

    /// True when Eigen is compiled in and not switched off.
    inline bool eigen_enabled() noexcept { return config::has_eigen && eigen_switch().load(std::memory_order_relaxed); }

    /// True when LAPACK is compiled in and not switched off.
    inline bool lapack_enabled() noexcept { return config::has_lapack && lapack_switch().load(std::memory_order_relaxed); }

    inline void enable_blas(bool on) noexcept { blas_switch().store(on); }
    inline void enable_onednn(bool on) noexcept { onednn_switch().store(on); }
    inline void enable_eigen(bool on) noexcept { eigen_switch().store(on); }
    inline void enable_lapack(bool on) noexcept { lapack_switch().store(on); }

    /// Run-time availability of a selector (compiled in, and switched on for the accelerators).
    template<selector B>
    bool enabled() noexcept {
        if constexpr (std::same_as<B, blas>) return blas_enabled();
        else if constexpr (std::same_as<B, onednn>) return onednn_enabled();
        else if constexpr (std::same_as<B, eigen>) return eigen_enabled();
        else if constexpr (std::same_as<B, lapack>) return lapack_enabled();
        else return true;
    }

    /// Which backend ran the last backend-dispatched operation on this thread
    /// (matmul, dot, element-wise binary/unary/pow, linalg, in-place axpy/scal, conv1d/2d/3d). For tests and diagnostics.
    inline kind& last_used() noexcept {
        thread_local kind k = kind::none;
        return k;
    }
    inline void note(kind k) noexcept { last_used() = k; }

    /// Element count from which `automatic` prefers oneDNN for element-wise work:
    /// below it the call overhead outweighs the gain. Explicit `onednn` ignores it.
    inline constexpr std::size_t onednn_min_elements = std::size_t{1} << 14;
    /// The same for Eigen (used by `pow`): below it `automatic` stays on the generic loop.
    inline constexpr std::size_t eigen_min_elements = std::size_t{1} << 14;
    /// Matrix elements (`m * n`) from which `automatic` prefers LAPACK or Eigen for solve / inv / det / svd.
    inline constexpr std::size_t linalg_min_elements = 64;
}
