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
        /// The sinusoidal table computed on the device, in the precision of `T`.
        template<typename T, device::kind D>
        tensor<T, D> sinusoid_table(std::size_t length, std::size_t dim, std::size_t offset) {
            using V = tensor<T, D>;
            const std::vector<std::ptrdiff_t> column{static_cast<std::ptrdiff_t>(length), 1};
            const V position = (V::arange(static_cast<T>(length)) + static_cast<T>(offset))
                                   .reshape(std::span<const std::ptrdiff_t>(column));
            const V i = V::arange(static_cast<T>(dim));
            const V pair = (i * static_cast<T>(0.5)).floor();
            const V freq = (pair * static_cast<T>(-2.0 * std::log(10000.0) / static_cast<double>(dim))).exp();
            const V angle = position * freq;
            const V odd = i - pair * static_cast<T>(2);   // 0 on even columns, 1 on odd ones
            return angle.sin() * (T{1} - odd) + angle.cos() * odd;
        }

        template<typename T, device::kind D = device::kind::cpu>
        tensor<T, D> rotate_pairs(const tensor<T, D>& x, std::size_t offset, double base, double sign) {
            if constexpr (D != device::kind::cpu) {
                using V = tensor<T, D>;
                if (x.size() == 0) return x;
                const std::size_t dim = x.shape().back(), length = x.shape()[x.ndim() - 2];
                std::vector<std::ptrdiff_t> pairs(x.shape().begin(), x.shape().end());
                pairs.back() = static_cast<std::ptrdiff_t>(dim / 2);
                pairs.push_back(2);
                const std::vector<std::ptrdiff_t> column{static_cast<std::ptrdiff_t>(length), 1};
                const V position = (V::arange(static_cast<T>(length)) + static_cast<T>(offset))
                                       .reshape(std::span<const std::ptrdiff_t>(column));
                const V freq = (V::arange(static_cast<T>(dim / 2)) *
                                static_cast<T>(-2.0 * std::log(base) / static_cast<double>(dim))).exp();
                const V angle = position * freq * static_cast<T>(sign);
                const V cs = angle.cos(), sn = angle.sin();
                const V split = x.copy().reshape(std::span<const std::ptrdiff_t>(pairs));
                const V a = split.select(-1, 0), b = split.select(-1, 1);
                const std::vector<std::ptrdiff_t> whole(x.shape().begin(), x.shape().end());
                return (a * cs - b * sn).stack(a * sn + b * cs, -1).copy().reshape(std::span<const std::ptrdiff_t>(whole));
            } else {
            const tensor<T, D> px = cognitive::detail::packed(x);
            tensor<T, D> out = tensor<T, D>::empty(x.shape());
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
}
