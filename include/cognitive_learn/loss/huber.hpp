#pragma once

/**
 * @file loss/huber.hpp
 * @brief Huber loss: `huber(prediction, target, reduction, delta)`.
 *
 * With d = p - t:
 *     e = 0.5 * d^2                      if |d| <= delta
 *     e = delta * (|d| - 0.5 * delta)    otherwise
 *
 * Gradient: d clipped to [-delta, delta], divided by N for `mean`.
 */

#include <cmath>

#include <cognitive/geometry/text.hpp>          // shape_text
#include <cognitive/log/report.hpp>         // log::raise
#include <cognitive/ops/clamp.hpp>          // clamp()
#include <cognitive/ops/reduce.hpp>         // sum(), mean()
#include <cognitive/ops/unary_math.hpp>     // abs()
#include <cognitive/tensor/core.hpp>        // tensor, operator +, -, *
#include <cognitive_learn/loss/reduction.hpp>
#include <cognitive_learn/module.hpp>

#include <concepts>

#include <cognitive/backend/selection.hpp>   // selector, automatic, native
#include <cognitive/ops/arithmetic.hpp>        // add<B>, subtract<B>, multiply<B>
#include <cognitive/ops/clamp.hpp>             // clamp<B>
#include <cognitive/ops/unary_math.hpp>        // abs<B>

namespace cognitive::learn::loss {
    /// Huber loss between `prediction` and `target`, which must have the same shape. `delta` must be > 0.
    template<backend::selector B = backend::automatic, typename T, device::kind D = device::kind::cpu>
    tensor<T, D> huber(const tensor<T, D>& prediction, const tensor<T, D>& target,
                    reduction how = reduction::mean, T delta = T{1}) {
        if (prediction.shape() != target.shape()) {
            log::raise<log::code::loss_shape_mismatch>("huber()",
                                                       cognitive::shape_text(prediction.shape()),
                                                       cognitive::shape_text(target.shape()));
        }
        if (!(delta > T{0}) || !std::isfinite(delta)) log::raise<log::code::huber_delta_invalid>("huber()", delta);
        if constexpr (D == device::kind::cpu && !std::same_as<B, backend::automatic>) {
            // The same formula, every step on `B` (`abs` has no BLAS routine, so `blas` is refused there).
            const tensor<T, D> d = cognitive::abs<B>(cognitive::subtract<B>(prediction, target));
            const tensor<T, D> quadratic = cognitive::clamp<B>(d, T{0}, delta);
            const tensor<T, D> squared = cognitive::multiply<B>(quadratic, quadratic);
            const tensor<T, D> head = cognitive::multiply<B>(squared, tensor<T, D>::full({}, T{0.5}));
            const tensor<T, D> tail = cognitive::multiply<B>(cognitive::subtract<B>(d, quadratic),
                                                             tensor<T, D>::full({}, delta));
            return detail::apply_reduction_on<B>(cognitive::add<B>(head, tail), how, "huber");
        }

        const tensor<T, D> a = (prediction - target).abs();
        const tensor<T, D> q = a.clamp(T{0}, delta);       // the quadratic part
        const tensor<T, D> per_element = q * q * T{0.5} + (a - q) * delta;
        return detail::apply_reduction(per_element, how, "huber");
    }
}
