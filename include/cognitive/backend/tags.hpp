#pragma once

#include <concepts>
#include <string_view>

#include <cognitive/config.hpp>

/**
 * @file tags.hpp
 * @brief Backend selectors: the types you put in `matmul<backend::blas>(a, b)`.
 *
 *   backend::automatic   the default: the best compiled-in backend that can take the call
 *   backend::native      the built-in kernels (always available, any element type)
 *   backend::blas        CBLAS: gemm / gemv / dot / axpy / scal; convolution as im2col + gemm   (float, double)
 *   backend::onednn      oneDNN: matmul, binary, eltwise, convolution (forward and backward)    (float)
 *   backend::eigen       Eigen: element-wise ops, matmul, linalg  (float, double); no convolution
 *   backend::lapack      LAPACK: solve / inv / det / svd          (float, double)
 *
 * An explicit backend is strict: if it is not compiled in, or cannot take the
 * call (element type, operand layout), the operation reports an error instead
 * of silently running somewhere else. `automatic` never fails because of a
 * backend: it falls back to `native`.
 */

namespace cognitive::backend {
    struct automatic {};
    struct native {};
    struct blas {};
    struct onednn {};
    struct eigen {};
    struct lapack {};

    template<class B>
    concept selector = std::same_as<B, automatic> || std::same_as<B, native> ||
                       std::same_as<B, blas> || std::same_as<B, onednn> || std::same_as<B, eigen> ||
                       std::same_as<B, lapack>;

    /// The backend that actually ran an operation (see `last_used()`).
    enum class kind { none, native, blas, onednn, eigen, lapack };

    constexpr std::string_view to_string(kind k) noexcept {
        switch (k) {
            case kind::native: return "native";
            case kind::blas:   return "blas";
            case kind::onednn: return "onednn";
            case kind::eigen:  return "eigen";
            case kind::lapack: return "lapack";
            default:           return "none";
        }
    }

    /// Compile-time: is this backend part of the build? (`automatic` and `native` always are.)
    template<selector B>
    inline constexpr bool compiled_in =
        std::same_as<B, automatic> || std::same_as<B, native> ||
        (std::same_as<B, blas> && config::has_blas) ||
        (std::same_as<B, onednn> && config::has_onednn) ||
        (std::same_as<B, eigen> && config::has_eigen) ||
        (std::same_as<B, lapack> && config::has_lapack);

    template<selector B>
    constexpr std::string_view name() noexcept {
        if constexpr (std::same_as<B, automatic>) return "automatic";
        else if constexpr (std::same_as<B, native>) return "native";
        else if constexpr (std::same_as<B, blas>) return "blas";
        else if constexpr (std::same_as<B, eigen>) return "eigen";
        else if constexpr (std::same_as<B, lapack>) return "lapack";
        else return "onednn";
    }

    /// Upper-case CMake option suffix: `-DCOGNITIVE_USE_<this>=ON`.
    template<selector B>
    constexpr std::string_view cmake_option() noexcept {
        if constexpr (std::same_as<B, blas>) return "BLAS";
        else if constexpr (std::same_as<B, onednn>) return "ONEDNN";
        else if constexpr (std::same_as<B, eigen>) return "EIGEN";
        else if constexpr (std::same_as<B, lapack>) return "LAPACK";
        else return "";
    }
}
