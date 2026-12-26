#pragma once

/**
 * @file loss/pair_check.hpp
 * @brief Argument checks shared by the losses on pairs of embeddings.
 */

#include <cstddef>

#include <cognitive/geometry/text.hpp>          // shape_text
#include <cognitive/geometry/validate.hpp>      // shape::normalize_dim
#include <cognitive/log/report.hpp>             // log::raise
#include <cognitive/tensor/tensor.hpp>
#include <cognitive_learn/module.hpp>
#include <cognitive_learn/text/token_id.hpp>    // read_flat

namespace cognitive::learn::loss::detail {
    /// `x1` and `x2` have the same shape, `target` has it without `dim` and holds only `a` or `b`.
    /// Returns the normalized `dim`.
    template<typename T>
    std::ptrdiff_t check_pair(const tensor<T>& x1, const tensor<T>& x2, const tensor<T>& target,
                              std::ptrdiff_t dim, T a, T b, const char* allowed, const char* where) {
        if (x1.shape() != x2.shape()) {
            log::raise<log::code::loss_shape_mismatch>(where, cognitive::shape_text(x1.shape()),
                                                       cognitive::shape_text(x2.shape()));
        }
        const std::size_t d = shape::normalize_dim(dim, x1.ndim(), where);
        shape_t expected;
        for (std::size_t i = 0; i < x1.shape().size(); ++i) {
            if (i != d) expected.push_back(x1.shape()[i]);
        }
        if (target.shape() != expected) {
            log::raise<log::code::loss_shape_mismatch>(where, cognitive::shape_text(expected),
                                                       cognitive::shape_text(target.shape()));
        }
        for (const T v : text::read_flat(target)) {
            if (v != a && v != b) log::raise<log::code::loss_target_value>(where, v, allowed);
        }
        return static_cast<std::ptrdiff_t>(d);
    }
}
