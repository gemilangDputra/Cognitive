#pragma once

/**
 * @file functional/positional.hpp
 * @brief `positional_encoding` (sinusoidal, added) and `rotary_embedding` (RoPE, rotated).
 *
 * Both take {..., length, dim}. `offset` is the position of the first step (for step-by-step decoding).
 * RoPE rotates the pairs (x[2i], x[2i+1]) by the angle `position / base^(2i / dim)`; `dim` must be even.
 */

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
#include <cognitive_learn/kernel/impl/positional.hpp>

namespace cognitive::learn::functional {
    /// The sinusoidal table {length, dim}: sin at even columns, cos at odd ones.
    template<typename T> requires properties::can_float_math<T>
    tensor<T> positional_table(std::size_t length, std::size_t dim, std::size_t offset = 0) {
        std::vector<T> table(length * dim);
        detail::sinusoid_fill(table.data(), length, dim, offset);
        return tensor<T>::from_flat(shape_t{length, dim}, table);
    }

    /// `x + table` for `x` {..., length, dim}.
    template<typename T>
    tensor<T> positional_encoding(const tensor<T>& x, std::size_t offset = 0) {
        if (x.ndim() < 2) log::raise<log::code::attention_shape>("positional_encoding()", "the input needs at least 2 dimensions");
        return x + positional_table<T>(x.shape()[x.ndim() - 2], x.shape().back(), offset);
    }

    /// Rotary position embedding (RoPE) of `x` {..., length, dim}, `dim` even.
    template<typename T> requires properties::can_float_math<T>
    tensor<T> rotary_embedding(const tensor<T>& x, std::size_t offset = 0, double base = 10000.0) {
        if (x.ndim() < 2 || x.shape().back() % 2 != 0) {
            log::raise<log::code::attention_shape>("rotary_embedding()", "it needs {..., length, dim} with an even dim");
        }
        tensor<T> out = detail::rotate_pairs(x, offset, base, 1.0);
        if constexpr (autograd::differentiable<T>) {
            if (autograd::needs_graph(x)) {
                autograd::record(out, "Rotary", std::array<const tensor<T>*, 1>{&x},
                    [offset, base](const tensor<T>& g) {
                        autograd::grad_list<T> r;
                        r.emplace_back(detail::rotate_pairs(g, offset, base, -1.0));   // the inverse rotation
                        return r;
                    });
            }
        }
        return out;
    }
}
