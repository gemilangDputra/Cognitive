#pragma once

/**
 * @file loss/hinge.hpp
 * @brief Hinge loss: `hinge(prediction, target, reduction)`, e = max(0, 1 - t * p) with t = -1 or 1.
 */

#include <cognitive/geometry/text.hpp>          // shape_text
#include <cognitive/log/report.hpp>             // log::raise
#include <cognitive/ops/clamp.hpp>
#include <cognitive_learn/loss/pair_check.hpp>
#include <cognitive_learn/loss/reduction.hpp>

#include <limits>

namespace cognitive::learn::loss {
    template<typename T, device::kind D = device::kind::cpu>
    tensor<T, D> hinge(const tensor<T, D>& prediction, const tensor<T, D>& target, reduction how = reduction::mean) {
        if (prediction.shape() != target.shape()) {
            log::raise<log::code::loss_shape_mismatch>("hinge()", cognitive::shape_text(prediction.shape()),
                                                       cognitive::shape_text(target.shape()));
        }
        detail::check_target_values(target, T{1}, T{-1}, "1 or -1", "hinge()");
        const tensor<T, D> goal = detail::guard_target(target, T{1}, T{-1});
        const tensor<T, D> margin = tensor<T, D>::ones_like(goal) - goal * prediction;
        return detail::apply_reduction(margin.clamp(T{0}, std::numeric_limits<T>::max()), how, "hinge");
    }
}
