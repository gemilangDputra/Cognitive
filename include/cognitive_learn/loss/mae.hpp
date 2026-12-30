#pragma once

/**
 * @file loss/mae.hpp
 * @brief Mean absolute error: `mae(prediction, target, reduction)`.
 *
 *     e_i = |p_i - t_i|
 *     mean:  L = (1/N) * sum(e_i)      gradient: dL/dp_i = sign(p_i - t_i) / N
 *     sum:   L = sum(e_i)              gradient: dL/dp_i = sign(p_i - t_i)
 *     none:  L_i = e_i                 one value per element; backward() needs a
 *                                      starting gradient or a reduction afterwards
 *
 * The gradient at p_i = t_i is not defined by calculus; the implementation of
 * abs() decides it (see the tests). Built from differentiable operations, so
 * autograd records it without a dedicated backward function.
 */

#include <cognitive/geometry/text.hpp>          // shape_text
#include <cognitive/log/report.hpp>         // log::raise
#include <cognitive/ops/reduce.hpp>         // sum(), mean()
#include <cognitive/ops/unary_math.hpp>     // abs()
#include <cognitive/tensor/core.hpp>        // tensor, operator -
#include <cognitive_learn/loss/reduction.hpp>
#include <cognitive_learn/module.hpp>

#include <concepts>

#include <cognitive/backend/selection.hpp>   // selector, automatic, native
#include <cognitive/ops/arithmetic.hpp>     // subtract<B>

namespace cognitive::learn::loss {
    /// Mean absolute error between `prediction` and `target`, which must have the same shape.
    template<backend::selector B = backend::automatic, typename T, device::kind D = device::kind::cpu>
    tensor<T, D> mae(const tensor<T, D>& prediction, const tensor<T, D>& target,
                  reduction how = reduction::mean) {
        if (prediction.shape() != target.shape()) {
            log::raise<log::code::loss_shape_mismatch>("mae()",
                                                       cognitive::shape_text(prediction.shape()),
                                                       cognitive::shape_text(target.shape()));
        }

        // A named CPU backend computes the difference and |.| on that backend (abs has no BLAS routine:
        // `abs<blas>` reports it as unsupported).
        if constexpr (D == device::kind::cpu && !std::same_as<B, backend::automatic>) {
            const tensor<T, D> absolute = cognitive::abs<B>(cognitive::subtract<B>(prediction, target));
            return detail::apply_reduction_on<B>(absolute, how, "mae");
        }
        const tensor<T, D> absolute = (prediction - target).abs();
        return detail::apply_reduction(absolute, how, "mae");
    }
}