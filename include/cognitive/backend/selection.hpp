#pragma once

#include <atomic>
#include <cstddef>

#include <cognitive/backend/tags.hpp>
#include <cognitive/config.hpp>

/**
 * @file selection.hpp
 * @brief Run-time switches for the `automatic` backend, and a record of what ran.
 *
 * The native kernels are the default and always exist. BLAS and oneDNN are
 * accelerators: compiled in only when CMake enabled them, and switchable at
 * run time, e.g. to compare results or timings:
 *
 * @code
 *   cognitive::backend::enable_blas(false);     // automatic no longer picks BLAS
 *   cognitive::backend::enable_onednn(false);   // ... nor oneDNN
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

    /// True when BLAS is compiled in and not switched off.
    inline bool blas_enabled() noexcept { return config::has_blas && blas_switch().load(std::memory_order_relaxed); }
    /// True when oneDNN is compiled in and not switched off.
    inline bool onednn_enabled() noexcept { return config::has_onednn && onednn_switch().load(std::memory_order_relaxed); }

    inline void enable_blas(bool on) noexcept { blas_switch().store(on); }
    inline void enable_onednn(bool on) noexcept { onednn_switch().store(on); }

    /// Run-time availability of a selector (compiled in, and switched on for the accelerators).
    template<selector B>
    bool enabled() noexcept {
        if constexpr (std::same_as<B, blas>) return blas_enabled();
        else if constexpr (std::same_as<B, onednn>) return onednn_enabled();
        else return true;
    }

    /// Which backend ran the last backend-dispatched operation on this thread
    /// (matmul, dot, element-wise binary/unary, in-place axpy/scal). For tests and diagnostics.
    inline kind& last_used() noexcept {
        thread_local kind k = kind::none;
        return k;
    }
    inline void note(kind k) noexcept { last_used() = k; }

    /// Element count from which `automatic` prefers oneDNN for element-wise work:
    /// below it the call overhead outweighs the gain. Explicit `onednn` ignores it.
    inline constexpr std::size_t onednn_min_elements = std::size_t{1} << 14;
}
