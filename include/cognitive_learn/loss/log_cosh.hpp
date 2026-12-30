#pragma once

/**
 * @file loss/log_cosh.hpp
 * @brief Log-cosh loss: `log_cosh(prediction, target, reduction)`, e = log(cosh(p - t)).
 *
 * Computed as d + softplus(-2d) - log 2, which does not overflow. Gradient: tanh(d).
 */

#include <cognitive/geometry/text.hpp>          // shape_text
#include <cognitive/log/report.hpp>             // log::raise
#include <cognitive_learn/activation/softplus.hpp>
#include <cognitive_learn/loss/reduction.hpp>

#include <numbers>

namespace cognitive::learn::loss {
    template<typename T, device::kind D = device::kind::cpu>
    tensor<T, D> log_cosh(const tensor<T, D>& prediction, const tensor<T, D>& target,
                          reduction how = reduction::mean) {
        if (prediction.shape() != target.shape()) {
            log::raise<log::code::loss_shape_mismatch>("log_cosh()", cognitive::shape_text(prediction.shape()),
                                                       cognitive::shape_text(target.shape()));
        }
        const tensor<T, D> d = prediction - target;
        const tensor<T, D> per_element = d + activation::softplus(d * T{-2}) - std::numbers::ln2_v<T>;
        return detail::apply_reduction(per_element, how, "log_cosh");
    }
}
