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

#include <cognitive/geometry/text.hpp>          // shape_text
#include <cognitive/log/report.hpp>         // log::raise
#include <cognitive/ops/reduce.hpp>         // sum(), mean()
#include <cognitive/tensor/core.hpp>        // tensor, operator -, *
#include <cognitive_learn/loss/reduction.hpp>
#include <cognitive_learn/module.hpp>

namespace cognitive::learn::loss {
    /// Mean squared error between `prediction` and `target`, which must have the same shape.
    template<typename T, device::kind D = device::kind::cpu>
    tensor<T, D> mse(const tensor<T, D>& prediction, const tensor<T, D>& target,
                  reduction how = reduction::mean) {
        if (prediction.shape() != target.shape()) {
            log::raise<log::code::loss_shape_mismatch>("mse()",
                                                       cognitive::shape_text(prediction.shape()),
                                                       cognitive::shape_text(target.shape()));
        }

        const tensor<T, D> diff = prediction - target;
        const tensor<T, D> squared = diff * diff;
        return detail::apply_reduction(squared, how, "mse");
    }
}