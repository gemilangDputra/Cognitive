#pragma once

#include <array>
#include <vector>
#include <cognitive/autograd/record.hpp>
#include <cognitive/kernel/native/accumulate.hpp>
#include <cognitive/ops/arithmetic.hpp>
#include <cognitive/kernel/native/elementwise.hpp>
#include <cognitive/kernel/native/sum_accumulator.hpp>
#include <cognitive/geometry/validate.hpp>
#include <cognitive/tensor/core.hpp>

/**
 * @file reduce.hpp
 * @brief Implementation behind cognitive/ops/reduce.hpp: validation, kernel calls, autograd.
 */

namespace cognitive::detail {
    /// Sums the elements of `t` along dimension `d` (already normalised) into a tensor of shape `t` with `d` of size 1.
    /// `mean` divides each sum by the length of `d` (in the wide type), otherwise the sums are returned.
    template<typename T>
    tensor<T> sum_along(const tensor<T>& t, std::size_t d, bool mean) {
        shape_t kept = t.shape();
        kept[d] = 1;
        tensor<T> out = tensor<T>::empty(kept);
        const std::size_t outputs = out.size();
        if (outputs == 0) return out;

        // Where each input element lands in the (row-major, packed) output: stride 0 along `d`.
        const shape_t to_out = out.broadcast_to(t.shape()).stride();
        std::vector<sum_accumulator<T>> acc(outputs);
        if (t.size() > 0) {
            const auto in = t.request_read();
            for_each_offset(t.shape(), [&](std::size_t from, std::size_t to) { acc[to].add(in.data()[from]); },
                            operand{&t.stride(), t.offset()}, operand{&to_out, 0});
        }
        const std::size_t count = t.shape()[d];
        auto write = out.request_write();
        for (std::size_t i = 0; i < outputs; ++i) write.data()[i] = mean ? acc[i].mean_over(count) : acc[i].sum();
        return out;
    }
}
