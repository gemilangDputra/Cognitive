#pragma once

#include <cognitive_learn/module.hpp>

#include <algorithm>
#include <climits>
#include <cstddef>
#include <type_traits>
#include <vector>

#include <cognitive/kernel/blas/blas.hpp>
#include <cognitive_learn/kernel/native/conv_native.hpp>
#include <cognitive_learn/functional/conv_plan.hpp>

/**
 * @file conv_blas.hpp
 * @brief Convolution on BLAS (float and double): im2col followed by one `gemm` per sample and group.
 *
 * Only compiled when `COGNITIVE_HAS_BLAS` is set.
 *
 *   forward          col = im2col(x);                y_g  = W_g . col
 *   backward data    dcol = W_g^T . gy_g;            gx  += col2im(dcol)
 *   backward weight  gW_g += gy_g . col^T            (summed over the batch)
 *
 * `col` is {C_in/groups * kernel volume, output volume}: one column per output position. It costs memory
 * (a kernel-volume times the size of one input sample), which is the price of using the tuned `gemm`.
 */

namespace cognitive::backend {
#if COGNITIVE_HAS_BLAS
    namespace detail_conv_blas {
        using cognitive::detail::conv_plan;
        using cognitive::detail::valid_range;

        inline void gemm(CBLAS_TRANSPOSE ta, CBLAS_TRANSPOSE tb, int m, int n, int k, const float* a, int lda,
                         const float* b, int ldb, float beta, float* c, int ldc) {
            COGNITIVE_CBLAS_FN(cblas_sgemm)(CblasRowMajor, ta, tb, m, n, k, 1.0f, a, lda, b, ldb, beta, c, ldc);
        }
        inline void gemm(CBLAS_TRANSPOSE ta, CBLAS_TRANSPOSE tb, int m, int n, int k, const double* a, int lda,
                         const double* b, int ldb, double beta, double* c, int ldc) {
            COGNITIVE_CBLAS_FN(cblas_dgemm)(CblasRowMajor, ta, tb, m, n, k, 1.0, a, lda, b, ldb, beta, c, ldc);
        }

        /// True when every dimension of the call fits the `int` that CBLAS takes.
        inline bool fits_int(const conv_plan& p) noexcept {
            const std::size_t limit = static_cast<std::size_t>(INT_MAX);
            return p.cin_g * p.kernel_volume() <= limit && p.out_volume() <= limit && p.cout_g <= limit;
        }

        /// Fills `col` ({cin_g * kernel volume, out volume}) from channel block `first_channel` of sample `x`.
        /// With `scatter` true it runs the other way: it adds `col` into `x` (col2im).
        template<class T, bool Scatter>
        void unfold(const conv_plan& p, std::conditional_t<Scatter, T, const T>* x, T* col) {
            const std::size_t ov = p.out_volume(), iv = p.in_volume();
            for (std::size_t cg = 0; cg < p.cin_g; ++cg) {
                auto* in = x + cg * iv;
                for (std::size_t kd = 0; kd < p.kernel[0]; ++kd)
                for (std::size_t kh = 0; kh < p.kernel[1]; ++kh)
                for (std::size_t kw = 0; kw < p.kernel[2]; ++kw) {
                    T* row = col + (cg * p.kernel_volume() + (kd * p.kernel[1] + kh) * p.kernel[2] + kw) * ov;
                    std::size_t dlo, dhi, hlo, hhi, wlo, whi;
                    valid_range(p.out[0], p.in[0], p.stride[0], p.pad[0], kd * p.dil[0], dlo, dhi);
                    valid_range(p.out[1], p.in[1], p.stride[1], p.pad[1], kh * p.dil[1], hlo, hhi);
                    valid_range(p.out[2], p.in[2], p.stride[2], p.pad[2], kw * p.dil[2], wlo, whi);
                    if constexpr (!Scatter) std::fill(row, row + ov, T{});
                    for (std::size_t od = dlo; od < dhi; ++od) {
                        const std::size_t id = od * p.stride[0] + kd * p.dil[0] - p.pad[0];
                        for (std::size_t oh = hlo; oh < hhi; ++oh) {
                            const std::size_t ih = oh * p.stride[1] + kh * p.dil[1] - p.pad[1];
                            auto* src = in + (id * p.in[1] + ih) * p.in[2];
                            T* dst = row + (od * p.out[1] + oh) * p.out[2];
                            for (std::size_t ow = wlo; ow < whi; ++ow) {
                                const std::size_t at = ow * p.stride[2] + kw * p.dil[2] - p.pad[2];
                                if constexpr (Scatter) src[at] += dst[ow];
                                else dst[ow] = src[at];
                            }
                        }
                    }
                }
            }
        }
    }

    /// Forward on BLAS. Returns false when a dimension does not fit CBLAS's `int`.
    template<blas_scalar T>
    bool conv_forward_blas(const detail::conv_plan& p, const T* x, const T* w, const T* b, T* y) {
        using namespace detail_conv_blas;
        if (!fits_int(p) || p.cin_g == 0) return false;
        const std::size_t ov = p.out_volume(), iv = p.in_volume(), rows = p.cin_g * p.kernel_volume();
        std::vector<T> col(rows * ov);
        for (std::size_t n = 0; n < p.batch; ++n) {
            for (std::size_t g = 0; g < p.groups; ++g) {
                unfold<T, false>(p, x + (n * p.cin + g * p.cin_g) * iv, col.data());
                T* out = y + (n * p.cout + g * p.cout_g) * ov;
                gemm(CblasNoTrans, CblasNoTrans, static_cast<int>(p.cout_g), static_cast<int>(ov),
                     static_cast<int>(rows), w + g * p.cout_g * rows, static_cast<int>(rows), col.data(),
                     static_cast<int>(ov), T{0}, out, static_cast<int>(ov));
            }
            if (b) {
                for (std::size_t co = 0; co < p.cout; ++co) {
                    T* out = y + (n * p.cout + co) * ov;
                    for (std::size_t i = 0; i < ov; ++i) out[i] += b[co];
                }
            }
        }
        return true;
    }

    template<blas_scalar T>
    bool conv_backward_data_blas(const detail::conv_plan& p, const T* w, const T* gy, T* gx) {
        using namespace detail_conv_blas;
        if (!fits_int(p) || p.cin_g == 0) return false;
        const std::size_t ov = p.out_volume(), iv = p.in_volume(), rows = p.cin_g * p.kernel_volume();
        std::fill(gx, gx + p.input_size(), T{});
        std::vector<T> col(rows * ov);
        for (std::size_t n = 0; n < p.batch; ++n) {
            for (std::size_t g = 0; g < p.groups; ++g) {
                gemm(CblasTrans, CblasNoTrans, static_cast<int>(rows), static_cast<int>(ov),
                     static_cast<int>(p.cout_g), w + g * p.cout_g * rows, static_cast<int>(rows),
                     gy + (n * p.cout + g * p.cout_g) * ov, static_cast<int>(ov), T{0}, col.data(),
                     static_cast<int>(ov));
                unfold<T, true>(p, gx + (n * p.cin + g * p.cin_g) * iv, col.data());
            }
        }
        return true;
    }

    template<blas_scalar T>
    bool conv_backward_weight_blas(const detail::conv_plan& p, const T* x, const T* gy, T* gw, T* gb) {
        using namespace detail_conv_blas;
        if (!fits_int(p) || p.cin_g == 0) return false;
        const std::size_t ov = p.out_volume(), iv = p.in_volume(), rows = p.cin_g * p.kernel_volume();
        std::fill(gw, gw + p.weight_size(), T{});
        if (gb) std::fill(gb, gb + p.cout, T{});
        std::vector<T> col(rows * ov);
        for (std::size_t n = 0; n < p.batch; ++n) {
            for (std::size_t g = 0; g < p.groups; ++g) {
                unfold<T, false>(p, x + (n * p.cin + g * p.cin_g) * iv, col.data());
                gemm(CblasNoTrans, CblasTrans, static_cast<int>(p.cout_g), static_cast<int>(rows),
                     static_cast<int>(ov), gy + (n * p.cout + g * p.cout_g) * ov, static_cast<int>(ov),
                     col.data(), static_cast<int>(ov), T{1}, gw + g * p.cout_g * rows, static_cast<int>(rows));
            }
            if (gb) {
                for (std::size_t co = 0; co < p.cout; ++co) {
                    const T* dy = gy + (n * p.cout + co) * ov;
                    for (std::size_t i = 0; i < ov; ++i) gb[co] += dy[i];
                }
            }
        }
        return true;
    }
#endif
}
