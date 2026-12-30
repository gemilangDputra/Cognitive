#pragma once

/**
 * @file loss/pair_check.hpp
 * @brief Argument checks shared by the losses with two allowed target values and on pairs of embeddings.
 */

#include <cstddef>

#include <cognitive/geometry/text.hpp>          // shape_text
#include <cognitive/geometry/validate.hpp>      // shape::normalize_dim
#include <cognitive/log/report.hpp>             // log::raise
#include <cognitive/tensor/tensor.hpp>
#include <cognitive_learn/device_checks.hpp>
#include <cognitive_learn/module.hpp>
#include <cognitive_learn/loss/host_values.hpp>

namespace cognitive::learn::loss::detail {
    /// `target` holds only `a` or `b`. On a device with checks off, `guard_target` handles the values.
    template<typename T, device::kind D = device::kind::cpu>
    void check_target_values(const tensor<T, D>& target, T a, T b, const char* allowed, const char* where) {
        if constexpr (D != device::kind::cpu) {
            if constexpr (!cognitive::learn::config::device_checks) {
                return;
            } else {
                if (((target == a) || (target == b)).all()) return;
                // Something is invalid: the host loop below names it.
            }
        }
        for (const T v : host_values(target)) {
            if (v != a && v != b) log::raise<log::code::loss_target_value>(where, v, allowed);
        }
    }

    /// `x1` and `x2` have the same shape, `target` has it without `dim` and holds only `a` or `b`.
    /// Returns the normalized `dim`.
    template<typename T, device::kind D = device::kind::cpu>
    std::ptrdiff_t check_pair(const tensor<T, D>& x1, const tensor<T, D>& x2, const tensor<T, D>& target,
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
        check_target_values(target, a, b, allowed, where);
        return static_cast<std::ptrdiff_t>(d);
    }

    /// `target`, with every value other than `a` and `b` turned into NaN when device checks are off.
    /// Otherwise `target` itself (`check_pair` has already refused bad values).
    template<typename T, device::kind D = device::kind::cpu>
    tensor<T, D> guard_target(const tensor<T, D>& target, T a, T b) {
        if constexpr (D != device::kind::cpu && !cognitive::learn::config::device_checks) {
            const tensor<T, D> valid = ((target == a) || (target == b)).template astype<T>();
            return target * (valid / valid);
        } else {
            return target;
        }
    }
}
