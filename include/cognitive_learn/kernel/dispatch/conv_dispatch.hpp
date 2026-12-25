#pragma once

#include <cognitive_learn/module.hpp>

#include <cstddef>
#include <string_view>

#include <cognitive/kernel/blas/blas.hpp>
#include <cognitive_learn/kernel/blas/conv_blas.hpp>
#include <cognitive_learn/kernel/onednn/conv_onednn.hpp>
#include <cognitive/backend/dispatch.hpp>
#include <cognitive/backend/selection.hpp>
#include <cognitive/backend/tags.hpp>
#include <cognitive_learn/kernel/native/conv_native.hpp>
#include <cognitive_learn/functional/conv_plan.hpp>

/**
 * @file conv_dispatch.hpp
 * @brief Picks the kernel that runs a convolution (forward, gradient of the input, gradient of the weight).
 *
 * `run_conv_forward<B>`, `run_conv_backward_data<B>` and `run_conv_backward_weight<B>` are what
 * `conv1d<B>`, `conv2d<B>` and `conv3d<B>` call (the backward ones run when a gradient is requested).
 * The selector `B` works as for `matmul`:
 *
 *   native      the built-in direct kernels, any element type
 *   blas        im2col + gemm on BLAS, or an error (not compiled in / not float or double)
 *   onednn      oneDNN convolution, or an error (not compiled in / not float / no implementation)
 *   eigen       an error: Eigen has no convolution
 *   lapack      an error: LAPACK has no convolution
 *   automatic   oneDNN (float, enough work), then BLAS (float or double, enough work), then native; never an error
 *
 * The run-time switches (`enable_onednn(false)`, `enable_blas(false)`) steer `automatic` only.
 */

namespace cognitive::backend {
    /// Multiply-adds from which `automatic` bothers oneDNN for a convolution.
    inline constexpr std::size_t onednn_min_conv_work = std::size_t{1} << 16;
    /// The same for BLAS (im2col costs a copy, so small convolutions stay native).
    inline constexpr std::size_t blas_min_conv_work = std::size_t{1} << 16;

    namespace detail_conv {
        inline std::string conv_text(const cognitive::detail::conv_plan& p) {
            return std::to_string(p.rank) + "-d, " + std::to_string(p.cin) + " -> " + std::to_string(p.cout) +
                   " channels";
        }
    }

    /// The three kernels share one dispatcher; `Op` names the kernel for reports.
    enum class conv_op { forward, backward_data, backward_weight };

    constexpr const char* to_string(conv_op o) noexcept {
        switch (o) {
            case conv_op::forward:         return "convolution";
            case conv_op::backward_data:   return "the gradient of the convolution input";
            default:                       return "the gradient of the convolution weight";
        }
    }


    namespace detail_conv {
        // One thin wrapper per accelerator and kernel: they exist (and return false) even when the backend is
        // not compiled in, so the dispatcher below needs no preprocessor.
        template<class T>
        bool forward_onednn([[maybe_unused]] const cognitive::detail::conv_plan& p, [[maybe_unused]] const T* x,
                            [[maybe_unused]] const T* w, [[maybe_unused]] const T* b, [[maybe_unused]] T* y) {
#if COGNITIVE_HAS_ONEDNN
            if constexpr (onednn_scalar<T>) return conv_forward_onednn(p, x, w, b, y);
#endif
            return false;
        }
        template<class T>
        bool forward_blas([[maybe_unused]] const cognitive::detail::conv_plan& p, [[maybe_unused]] const T* x,
                          [[maybe_unused]] const T* w, [[maybe_unused]] const T* b, [[maybe_unused]] T* y) {
#if COGNITIVE_HAS_BLAS
            if constexpr (blas_scalar<T>) return conv_forward_blas(p, x, w, b, y);
#endif
            return false;
        }
        template<class T>
        bool data_onednn([[maybe_unused]] const cognitive::detail::conv_plan& p, [[maybe_unused]] const T* w,
                         [[maybe_unused]] const T* gy, [[maybe_unused]] T* gx) {
#if COGNITIVE_HAS_ONEDNN
            if constexpr (onednn_scalar<T>) return conv_backward_data_onednn(p, w, gy, gx);
#endif
            return false;
        }
        template<class T>
        bool data_blas([[maybe_unused]] const cognitive::detail::conv_plan& p, [[maybe_unused]] const T* w,
                       [[maybe_unused]] const T* gy, [[maybe_unused]] T* gx) {
#if COGNITIVE_HAS_BLAS
            if constexpr (blas_scalar<T>) return conv_backward_data_blas(p, w, gy, gx);
#endif
            return false;
        }
        template<class T>
        bool weight_onednn([[maybe_unused]] const cognitive::detail::conv_plan& p, [[maybe_unused]] const T* x,
                           [[maybe_unused]] const T* gy, [[maybe_unused]] T* gw, [[maybe_unused]] T* gb) {
#if COGNITIVE_HAS_ONEDNN
            if constexpr (onednn_scalar<T>) return conv_backward_weight_onednn(p, x, gy, gw, gb);
#endif
            return false;
        }
        template<class T>
        bool weight_blas([[maybe_unused]] const cognitive::detail::conv_plan& p, [[maybe_unused]] const T* x,
                         [[maybe_unused]] const T* gy, [[maybe_unused]] T* gw, [[maybe_unused]] T* gb) {
#if COGNITIVE_HAS_BLAS
            if constexpr (blas_scalar<T>) return conv_backward_weight_blas(p, x, gy, gw, gb);
#endif
            return false;
        }
    }

    namespace detail_conv {
        /// Tries the accelerator kernels of `automatic`; `f_onednn` and `f_blas` return true when they ran.
        template<class T, class OneDnn, class Blas>
        bool run_automatic(const cognitive::detail::conv_plan& p, [[maybe_unused]] std::string_view where,
                           [[maybe_unused]] conv_op op, [[maybe_unused]] OneDnn&& f_onednn,
                           [[maybe_unused]] Blas&& f_blas) {
            [[maybe_unused]] const std::size_t work = p.work();
#if COGNITIVE_HAS_ONEDNN
            if constexpr (onednn_scalar<T>) {
                if (onednn_enabled() && work >= onednn_min_conv_work) {
                    if (f_onednn()) { note(kind::onednn); return true; }
                    log::info<log::code::onednn_fallback>(where, to_string(op), conv_text(p));
                }
            }
#endif
#if COGNITIVE_HAS_BLAS
            if constexpr (blas_scalar<T>) {
                if (blas_enabled() && work >= blas_min_conv_work) {
                    if (f_blas()) { note(kind::blas); return true; }
                    log::info<log::code::blas_fallback>(where, conv_text(p));
                }
            }
#endif
            return false;
        }

        /// The strict backends. `f_blas` / `f_onednn` are called only when the backend can take the element type.
        template<selector B, class T, class OneDnn, class Blas, class Native>
        void run(const cognitive::detail::conv_plan& p, std::string_view where, conv_op op, OneDnn&& f_onednn,
                 Blas&& f_blas, Native&& f_native) {
            if constexpr (std::same_as<B, native>) {
                f_native();
                note(kind::native);
            } else if constexpr (std::same_as<B, blas>) {
                if constexpr (!config::has_blas) {
                    detail_dispatch::not_compiled<B>(where);
                } else if constexpr (!blas_scalar<T>) {
                    detail_dispatch::unsupported<B>(where, to_string(op), "the element type is not float or double");
                } else {
                    if (!f_blas()) detail_dispatch::unsupported<B>(where, to_string(op), "a size BLAS cannot take");
                    note(kind::blas);
                }
            } else if constexpr (std::same_as<B, onednn>) {
                if constexpr (!config::has_onednn) {
                    detail_dispatch::not_compiled<B>(where);
                } else if constexpr (!onednn_scalar<T>) {
                    detail_dispatch::unsupported<B>(where, to_string(op), "the element type is not float");
                } else {
                    if (!f_onednn()) {
                        detail_dispatch::unsupported<B>(where, to_string(op), "oneDNN has no implementation for these sizes");
                    }
                    note(kind::onednn);
                }
            } else if constexpr (std::same_as<B, eigen>) {
                if constexpr (!config::has_eigen) detail_dispatch::not_compiled<B>(where);
                else detail_dispatch::unsupported<B>(where, to_string(op), "Eigen has no convolution");
            } else if constexpr (std::same_as<B, lapack>) {
                if constexpr (!config::has_lapack) detail_dispatch::not_compiled<B>(where);
                else detail_dispatch::unsupported<B>(where, to_string(op), "LAPACK only has solve / inv / det / svd");
            } else {   // automatic
                if (!run_automatic<T>(p, where, op, f_onednn, f_blas)) {
                    f_native();
                    note(kind::native);
                }
            }
        }
    }

    /// `y = conv(x, w) + b` (`b` may be null) on backend `B`; all arrays packed row-major.
    template<selector B, class T>
    void run_conv_forward(const cognitive::detail::conv_plan& p, const T* x, const T* w, const T* b, T* y,
                          std::string_view where) {
        detail_conv::run<B, T>(
            p, where, conv_op::forward,
            [&] { return detail_conv::forward_onednn(p, x, w, b, y); },
            [&] { return detail_conv::forward_blas(p, x, w, b, y); },
            [&] { cognitive::detail::conv_forward_native(p, x, w, b, y); });
    }

    template<selector B, class T>
    void run_conv_backward_data(const cognitive::detail::conv_plan& p, const T* w, const T* gy, T* gx,
                                std::string_view where) {
        detail_conv::run<B, T>(
            p, where, conv_op::backward_data,
            [&] { return detail_conv::data_onednn(p, w, gy, gx); },
            [&] { return detail_conv::data_blas(p, w, gy, gx); },
            [&] { cognitive::detail::conv_backward_data_native(p, w, gy, gx); });
    }

    template<selector B, class T>
    void run_conv_backward_weight(const cognitive::detail::conv_plan& p, const T* x, const T* gy, T* gw, T* gb,
                                  std::string_view where) {
        detail_conv::run<B, T>(
            p, where, conv_op::backward_weight,
            [&] { return detail_conv::weight_onednn(p, x, gy, gw, gb); },
            [&] { return detail_conv::weight_blas(p, x, gy, gw, gb); },
            [&] { cognitive::detail::conv_backward_weight_native(p, x, gy, gw, gb); });
    }
}
