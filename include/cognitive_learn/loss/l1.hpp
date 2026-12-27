#pragma once

/**
 * @file loss/l1.hpp
 * @brief L1 loss: `l1(prediction, target, reduction)`. The same quantity as `mae`, under its other common name.
 */

#include <cognitive/geometry/text.hpp>          // shape_text
#include <cognitive/log/report.hpp>             // log::raise
#include <cognitive_learn/loss/mae.hpp>
#include <cognitive_learn/loss/reduction.hpp>
#include <cognitive_learn/module.hpp>

namespace cognitive::learn::loss {
    template<typename T, device::kind D = device::kind::cpu>
    tensor<T, D> l1(const tensor<T, D>& prediction, const tensor<T, D>& target, reduction how = reduction::mean) {
        if (prediction.shape() != target.shape()) {
            log::raise<log::code::loss_shape_mismatch>("l1()", cognitive::shape_text(prediction.shape()),
                                                       cognitive::shape_text(target.shape()));
        }
        return mae(prediction, target, how);
    }
}
