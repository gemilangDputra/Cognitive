#pragma once

#include <algorithm>
#include <string_view>
#include <utility>

#include <cognitive/geometry/iterate.hpp>
#include <cognitive/tensor/paired_read.hpp>
#include <cognitive/properties/is_contiguous.hpp>
#include <cognitive/geometry/broadcast.hpp>
#include <cognitive/tensor/declaration.hpp>

/**
 * @file elementwise.hpp
 * @brief The element-wise kernels behind the operators (no autograd here).
 *
 * Three paths, fastest first: both operands packed row-major with the output
 * shape (one flat loop the compiler can vectorise), one operand a single
 * value (flat loop with the value held in a register), and the general
 * strided walk with broadcasting.
 */

namespace cognitive::detail {
    /// Elements are one packed run in logical order.
    template<typename T>
    bool is_flat(const tensor<T>& t) {
        return t.layout() == layout::row_major && properties::is_contiguous(t);
    }

    /// `out = op(a, b)` after broadcasting both inputs against each other; the
    /// result has element type `R` (`bool` for comparisons).
    template<typename R, typename T, typename Op>
    tensor<R> broadcast_map(const tensor<T>& a, const tensor<T>& b, Op op, std::string_view where) {
        const shape_t out_shape = shape::broadcast_shapes(a.shape(), b.shape(), where);
        tensor<R> out = tensor<R>::empty(out_shape);
        const std::size_t n = out.size();
        if (n == 0) return out;

        const paired_read<T> in(a, b);
        auto write = out.request_write();
        R* r = write.data();
        const T* pa = in.a() + a.offset();
        const T* pb = in.b() + b.offset();

        const bool a_full = a.shape() == out_shape && is_flat(a);
        const bool b_full = b.shape() == out_shape && is_flat(b);

        if (a_full && b_full) {
            for (std::size_t i = 0; i < n; ++i) r[i] = static_cast<R>(op(pa[i], pb[i]));
        } else if (a_full && b.size() == 1) {
            const T s = *pb;
            for (std::size_t i = 0; i < n; ++i) r[i] = static_cast<R>(op(pa[i], s));
        } else if (b_full && a.size() == 1) {
            const T s = *pa;
            for (std::size_t i = 0; i < n; ++i) r[i] = static_cast<R>(op(s, pb[i]));
        } else {
            const shape_t sa = shape::broadcast_stride(a.shape(), a.stride(), out_shape, where);
            const shape_t sb = shape::broadcast_stride(b.shape(), b.stride(), out_shape, where);
            for_each_offset(out_shape,
                            [&](std::size_t ia, std::size_t ib, std::size_t io) {
                                r[io] = static_cast<R>(op(in.a()[ia], in.b()[ib]));
                            },
                            operand{&sa, a.offset()}, operand{&sb, b.offset()}, operand{&out.stride(), 0});
        }
        return out;
    }

    /// `out = op(a, b)` with the element type of the inputs.
    template<typename T, typename Op>
    tensor<T> broadcast_apply(const tensor<T>& a, const tensor<T>& b, Op op, std::string_view where) {
        return broadcast_map<T>(a, b, std::move(op), where);
    }

    /// `out = op(a)` element by element, the result having element type `R`.
    template<typename R, typename T, typename Op>
    tensor<R> map_to(const tensor<T>& a, Op op) {
        tensor<R> out = tensor<R>::empty(a.shape());
        const std::size_t n = out.size();
        if (n == 0) return out;

        const auto in = a.request_read();
        auto write = out.request_write();
        R* r = write.data();

        if (is_flat(a)) {
            const T* p = in.data() + a.offset();
            for (std::size_t i = 0; i < n; ++i) r[i] = static_cast<R>(op(p[i]));
        } else {
            for_each_offset(a.shape(), [&](std::size_t ia, std::size_t io) { r[io] = static_cast<R>(op(in.data()[ia])); },
                            operand{&a.stride(), a.offset()}, operand{&out.stride(), 0});
        }
        return out;
    }

    /// `out = op(a)` element by element, same element type.
    template<typename T, typename Op>
    tensor<T> map_apply(const tensor<T>& a, Op op) { return map_to<T>(a, std::move(op)); }

    /// The tensor itself when it is one packed row-major run, else a packed copy.
    template<typename T>
    tensor<T> packed(const tensor<T>& t) {
        return is_flat(t) ? t : map_apply(t, [](const T& x) { return x; });
    }
}
