#pragma once

#include <cstddef>
#include <string>
#include <string_view>

#include <cognitive/kernel/blas/blas.hpp>
#include <cognitive/kernel/eigen/eigen.hpp>
#include <cognitive/kernel/onednn/onednn.hpp>
#include <cognitive/backend/selection.hpp>
#include <cognitive/backend/tags.hpp>
#include <cognitive/log/report.hpp>
#include <cognitive/kernel/native/matmul_native.hpp>
#include <cognitive/geometry/matmul_plan.hpp>

/**
 * @file dispatch.hpp
 * @brief Picks the kernel that runs a matrix product.
 *
 * `run_matmul<B>` is what `matmul<B>(a, b)` calls.
 *
 *   native      the built-in kernel, any element type
 *   blas        BLAS or an error (not compiled in / not float or double / layout)
 *   onednn      oneDNN or an error (not compiled in / not float / layout)
 *   eigen       Eigen or an error (not compiled in / not float or double / empty matrix)
 *   automatic   BLAS, then oneDNN, then Eigen (the last two for large products), then
 *               native; never an error
 */

namespace cognitive::backend {
    /// Multiply-adds from which `automatic` bothers oneDNN for a product.
    inline constexpr std::size_t onednn_min_matmul_work = std::size_t{1} << 16;
    /// The same for Eigen.
    inline constexpr std::size_t eigen_min_matmul_work = std::size_t{1} << 16;

    namespace detail_dispatch {
        template<selector B>
        [[noreturn]] void not_compiled(std::string_view where) {
            log::raise<log::code::backend_not_compiled>(where, name<B>(), cmake_option<B>());
        }

        template<selector B>
        [[noreturn]] void unsupported(std::string_view where, std::string_view what, std::string_view why) {
            log::raise<log::code::backend_unsupported>(where, name<B>(), what, why);
        }

        inline std::string product_text(const detail::matmul_plan& p) {
            return std::to_string(p.M) + "x" + std::to_string(p.K) + " . " + std::to_string(p.K) + "x" +
                   std::to_string(p.N);
        }
    }

    /// Runs every batch of the product `a . b` into `out` with backend `B`.
    template<selector B, class T>
    void run_matmul(const detail::matmul_plan& p, const T* a, const T* b, T* out, std::string_view where) {
        if constexpr (std::same_as<B, native>) {
            detail::matmul_native(p, a, b, out);
            note(kind::native);
        } else if constexpr (std::same_as<B, blas>) {
            if constexpr (!config::has_blas) {
                detail_dispatch::not_compiled<B>(where);
            } else if constexpr (!blas_scalar<T>) {
                detail_dispatch::unsupported<B>(where, "matmul", "the element type is not float or double");
            } else {
                if (!matmul_batches(p, a, b, out)) {
                    detail_dispatch::unsupported<B>(where, "matmul", blas_layout_reason);
                }
                note(kind::blas);
            }
        } else if constexpr (std::same_as<B, onednn>) {
            if constexpr (!config::has_onednn) {
                detail_dispatch::not_compiled<B>(where);
            } else if constexpr (!onednn_scalar<T>) {
                detail_dispatch::unsupported<B>(where, "matmul", "the element type is not float");
            } else {
                if (!matmul_batches(p, a, b, out)) {
                    detail_dispatch::unsupported<B>(where, "matmul", "an operand layout or size oneDNN cannot take");
                }
                note(kind::onednn);
            }
        } else if constexpr (std::same_as<B, lapack>) {
            if constexpr (!config::has_lapack) detail_dispatch::not_compiled<B>(where);
            else detail_dispatch::unsupported<B>(where, "matmul", "LAPACK only has solve / inv / det / svd");
        } else if constexpr (std::same_as<B, eigen>) {
            if constexpr (!config::has_eigen) {
                detail_dispatch::not_compiled<B>(where);
            } else if constexpr (!eigen_scalar<T>) {
                detail_dispatch::unsupported<B>(where, "matmul", "the element type is not float or double");
            } else {
#if COGNITIVE_HAS_EIGEN
                if (!eigen_matmul(p, a, b, out)) {
                    detail_dispatch::unsupported<B>(where, "matmul", "an empty matrix, which the native kernel handles");
                }
                note(kind::eigen);
#endif
            }
        } else {   // automatic
#if COGNITIVE_HAS_BLAS
            if constexpr (blas_scalar<T>) {
                if (blas_enabled()) {
                    if (matmul_batches(p, a, b, out)) { note(kind::blas); return; }
                    log::info<log::code::blas_fallback>(where, detail_dispatch::product_text(p));
                }
            }
#endif
#if COGNITIVE_HAS_ONEDNN
            if constexpr (onednn_scalar<T>) {
                if (onednn_enabled() && p.M * p.N * p.K >= onednn_min_matmul_work) {
                    if (matmul_batches(p, a, b, out)) { note(kind::onednn); return; }
                    log::info<log::code::onednn_fallback>(where, "matmul", detail_dispatch::product_text(p));
                }
            }
#endif
#if COGNITIVE_HAS_EIGEN
            if constexpr (eigen_scalar<T>) {
                if (eigen_enabled() && p.M * p.N * p.K >= eigen_min_matmul_work) {
                    if (eigen_matmul(p, a, b, out)) { note(kind::eigen); return; }
                }
            }
#endif
            detail::matmul_native(p, a, b, out);
            note(kind::native);
        }
    }
}
