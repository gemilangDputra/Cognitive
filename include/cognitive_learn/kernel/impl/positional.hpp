#pragma once

#include <cmath>
#include <cstddef>
#include <vector>
#include <cognitive_learn/kernel/native/positional_native.hpp>
#include <cognitive/autograd/record.hpp>
#include <cognitive/log/report.hpp>
#include <cognitive/kernel/native/elementwise.hpp>
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/tensor/tensor.hpp>
#include <cognitive_learn/module.hpp>

/**
 * @file positional.hpp
 * @brief Implementation behind cognitive_learn/functional/positional.hpp: validation, kernel calls, autograd.
 */

namespace cognitive::learn::functional {
    namespace detail {
        /// Rotates every pair by its angle times `sign`; no autograd.
        template<typename T>
        tensor<T> rotate_pairs(const tensor<T>& x, std::size_t offset, double base, double sign) {
            const tensor<T> px = cognitive::detail::packed(x);
            tensor<T> out = tensor<T>::empty(x.shape());
            if (out.size() == 0) return out;
            const std::size_t dim = x.shape().back();
            const std::size_t length = x.shape()[x.ndim() - 2];
            const auto in = px.request_read();
            auto write = out.request_write();
            const T* src = in.data() + px.offset();
            T* dst = write.data();
            detail::rotate_pairs_kernel(src, dst, out.size(), dim, length, offset, base, sign);
            return out;
        }
    }
}
