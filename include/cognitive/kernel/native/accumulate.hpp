#pragma once

#include <cognitive/geometry/iterate.hpp>
#include <cognitive/log/report.hpp>
#include <cognitive/kernel/native/checked.hpp>
#include <cognitive/properties/is_contiguous.hpp>
#include <cognitive/tensor/declaration.hpp>

/**
 * @file accumulate.hpp
 * @brief `dst += src` into a (possibly broadcast) view, and `sum_to`.
 *
 * One primitive serves three jobs. If `dst` has stride-0 dimensions (a
 * broadcast view of a smaller tensor), repeated writes land on the same
 * element and add up: that *is* a reduction. So `sum_to` (undo a
 * broadcast), `sum(dim)` and the backward of every view (scatter the
 * gradient back into a zero tensor) are all `accumulate_into`.
 */

namespace cognitive::detail {
    /// Both are one packed row-major run (so a flat loop is valid).
    template<typename T>
    bool is_flat_pair(const tensor<T>& a, const tensor<T>& b) {
        return a.layout() == layout::row_major && b.layout() == layout::row_major &&
               properties::is_contiguous(a) && properties::is_contiguous(b);
    }

    /// `dst[i] = dst[i] + src[i]` for equal shapes; `dst` may alias itself (stride 0).
    template<typename T>
    void accumulate_into(tensor<T> dst, const tensor<T>& src) {
        const std::size_t n = dst.size();
        if (n == 0) return;
        if (dst.shares_storage_with(src)) log::raise<log::code::lock_self_deadlock>("accumulate_into()");

        const auto in = src.request_read();
        auto out = dst.request_write();
        const T* pi = in.data();
        T* po = out.data();

        if (is_flat_pair(dst, src)) {
            const T* a = pi + src.offset();
            T* b = po + dst.offset();
            for (std::size_t i = 0; i < n; ++i) b[i] = checked::add(b[i], a[i]);
        } else {
            for_each_offset(dst.shape(), [&](std::size_t is, std::size_t id) { po[id] = checked::add(po[id], pi[is]); },
                            operand{&src.stride(), src.offset()}, operand{&dst.stride(), dst.offset()});
        }
    }

    /// Sum of `g` down to `target` (the reverse of broadcasting `target` to `g.shape()`).
    template<typename T>
    tensor<T> sum_to(const tensor<T>& g, const shape_t& target) {
        if (g.shape() == target) return g;
        tensor<T> out = tensor<T>::zeros(target);
        accumulate_into(out.broadcast_to(g.shape()), g);
        return out;
    }
}
