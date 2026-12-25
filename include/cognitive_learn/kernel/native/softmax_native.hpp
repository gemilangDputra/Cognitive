#pragma once

#include <cmath>
#include <cstddef>
#include <type_traits>
#include <cognitive/kernel/native/elementwise.hpp>
#include <cognitive/tensor/core.hpp>
#include <cognitive_learn/module.hpp>

/**
 * @file softmax_native.hpp
 * @brief Built-in softmax loop.
 */

namespace cognitive::learn::activation::detail {
    /// The number type the softmax arithmetic runs in: `T` for the built-in floating types, else `long double`.
    template<class T>
    using softmax_arith = std::conditional_t<std::is_floating_point_v<T>, T, long double>;

    /// Product of the dimensions after `d` (the stride of one step along `d` in a packed row-major array).
    inline std::size_t inner_size(const shape_t& shape, std::size_t d) {
        std::size_t inner = 1;
        for (std::size_t i = d + 1; i < shape.size(); ++i) inner *= shape[i];
        return inner;
    }

    /// Generic loop: `out = softmax(a)` along `d`, a packed copy of `a` read in row-major order.
    template<typename T>
    tensor<T> softmax_native(const tensor<T>& a, std::size_t d) {
        using F = softmax_arith<T>;
        tensor<T> out = tensor<T>::empty(a.shape());
        if (out.size() == 0) return out;

        const std::size_t length = a.shape()[d];
        const std::size_t inner = inner_size(a.shape(), d);
        const std::size_t outer = out.size() / (length * inner);
        const tensor<T> pa = cognitive::detail::packed(a);
        const auto in = pa.request_read();
        auto write = out.request_write();
        const T* x = in.data() + pa.offset();
        T* y = write.data();

        for (std::size_t o = 0; o < outer; ++o) {
            for (std::size_t i = 0; i < inner; ++i) {
                const std::size_t base = o * length * inner + i;
                T m = x[base];
                for (std::size_t k = 1; k < length; ++k) {
                    const T& v = x[base + k * inner];
                    if (m < v) m = v;
                }
                F sum{};
                for (std::size_t k = 0; k < length; ++k) {
                    const F e = std::exp(static_cast<F>(x[base + k * inner]) - static_cast<F>(m));
                    y[base + k * inner] = static_cast<T>(e);
                    sum += e;
                }
                for (std::size_t k = 0; k < length; ++k) {
                    y[base + k * inner] = static_cast<T>(static_cast<F>(y[base + k * inner]) / sum);
                }
            }
        }
        return out;
    }
}
