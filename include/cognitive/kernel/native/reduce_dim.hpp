#pragma once

#include <cstddef>
#include <string_view>

#include <cognitive/geometry/iterate.hpp>
#include <cognitive/tensor/declaration.hpp>

/**
 * @file reduce_dim.hpp
 * @brief The kernel behind every reduction along one dimension.
 */

namespace cognitive::detail {
    /// `v` without entry `d`.
    inline shape_t without_dim(const shape_t& v, std::size_t d) {
        shape_t r(v);
        r.erase(r.begin() + static_cast<std::ptrdiff_t>(d));
        return r;
    }

    /**
     * @brief Reduces `t` along dimension `d` (already normalised) with `lane`.
     *
     * `lane(const T* first, std::size_t step, std::size_t length) -> R` is
     * called once per output element, in logical order, with the elements of
     * one lane at `first[0], first[step], ...`. The result has dimension `d`
     * removed, or kept with size 1 when `keepdim`. It never carries a graph
     * (the callers record the operation).
     */
    template<typename R, typename T, typename Lane>
    tensor<R> reduce_dim(const tensor<T>& t, std::size_t d, bool keepdim, Lane lane) {
        const shape_t outer = without_dim(t.shape(), d);
        const std::size_t length = t.shape()[d];
        tensor<R> out = tensor<R>::empty(outer);

        if (out.size() > 0) {
            const shape_t outer_stride = without_dim(t.stride(), d);
            const std::size_t step = t.stride()[d];
            const auto in = t.request_read();
            auto write = out.request_write();
            R* r = write.data();
            for_each_offset(outer, [&](std::size_t from, std::size_t to) { r[to] = lane(in.data() + from, step, length); },
                            operand{&outer_stride, t.offset()}, operand{&out.stride(), 0});
        }
        return keepdim ? out.unsqueeze(static_cast<std::ptrdiff_t>(d)) : out;
    }
}
