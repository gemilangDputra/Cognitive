#pragma once

/**
 * @file loss/mse.hpp
 * @brief Mean squared error: `mse(prediction, target, reduction)`.
 *
 *     e_i = (p_i - t_i)^2
 *     mean:  L = (1/N) * sum(e_i)      gradient: dL/dp_i = (2/N) * (p_i - t_i)
 *     sum:   L = sum(e_i)              gradient: dL/dp_i = 2 * (p_i - t_i)
 *     none:  L_i = e_i                 one value per element; backward() needs a
 *                                      starting gradient or a reduction afterwards
 *
 * Built from differentiable operations, so autograd records it without a dedicated
 * backward function.
 */

#include <cognitive/backend/dispatch.hpp>      // detail_dispatch::unsupported
#include <cognitive/backend/selection.hpp>     // selector, automatic, native
#include <cognitive/geometry/text.hpp>         // shape_text
#include <cognitive/log/report.hpp>            // log::raise
#include <cognitive/ops/arithmetic.hpp>        // subtract<B>, multiply<B>
#include <cognitive/ops/matmul.hpp>            // matmul<B>
#include <cognitive/ops/reduce.hpp>            // sum(), mean()
#include <cognitive/tensor/core.hpp>           // tensor
#include <cognitive_learn/loss/reduction.hpp>

namespace cognitive::learn::loss {
    /// Mean squared error between `prediction` and `target`, which must have the same shape.
    template<backend::selector B = backend::automatic, typename T, device::kind D = device::kind::cpu>
    tensor<T, D> mse(const tensor<T, D>& prediction, const tensor<T, D>& target,
                     reduction how = reduction::mean) {
        if (prediction.shape() != target.shape()) {
            log::raise<log::code::loss_shape_mismatch>("mse()",
                                                       cognitive::shape_text(prediction.shape()),
                                                       cognitive::shape_text(target.shape()));
        }

        // Generic path: the default operators, the same values as before.
        // OpenCL tensors and the automatic backend take it.
        if constexpr (D != device::kind::cpu || std::same_as<B, backend::automatic>) {
            const tensor<T, D> diff = prediction - target;
            const tensor<T, D> squared = diff * diff;
            return detail::apply_reduction(squared, how, "mse");
        } else {
            const tensor<T, D> diff = cognitive::subtract<B>(prediction, target);

            if constexpr (std::same_as<B, backend::blas>) {
                // BLAS has no element-wise multiply: the sum of squares is `row . column`, one gemm.
                if (how == reduction::none) {
                    backend::detail_dispatch::unsupported<backend::blas>(
                        "mse()", "reduction none",
                        "BLAS has no element-wise multiply, so per-element squares cannot be formed");
                }
                const auto n = static_cast<std::ptrdiff_t>(diff.size());
                const tensor<T, D> row = diff.reshape({1, n});
                const tensor<T, D> column = diff.reshape({n, 1});
                const tensor<T, D> total = cognitive::matmul<backend::blas>(row, column).reshape({});
                if (how == reduction::sum) return total;
                return total / static_cast<T>(diff.size());
            } else {
                // native / eigen / onednn: element-wise multiply, then the reduction, both on the backend.
                const tensor<T, D> squared = cognitive::multiply<B>(diff, diff);
                return detail::apply_reduction_on<B>(squared, how, "mse");
            }
        }
    }
}
