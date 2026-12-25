#pragma once

#include <algorithm>
#include <string_view>

#include <cognitive/tensor/definition.hpp>
#include <cognitive/geometry/text.hpp>
#include <cognitive/log/report.hpp>

namespace cognitive::shape {
    /**
     * @brief Strides that read `shape` as if it had the shape `target`.
     *
     * Dimensions are aligned on the right (numpy); a stretched dimension (of
     * size 1, or a missing leading one) gets stride 0, so one element is read
     * repeatedly and nothing is copied.
     */
    inline shape_t broadcast_stride(const shape_t& shape, const shape_t& stride,
                                    const shape_t& target, std::string_view where) {
        if (shape.size() > target.size()) {
            log::raise<log::code::broadcast_rank>(where, shape_text(shape), shape_text(target),
                                                  shape.size(), target.size());
        }
        shape_t result(target.size(), 0);
        const std::size_t lead = target.size() - shape.size();
        for (std::size_t d = 0; d < shape.size(); ++d) {
            const std::size_t to = d + lead;
            if (shape[d] == target[to]) {
                result[to] = stride[d];
            } else if (shape[d] != 1) {
                log::raise<log::code::broadcast_size>(
                    where, shape_text(shape), shape_text(target), shape[d], target[to],
                    static_cast<std::ptrdiff_t>(to) - static_cast<std::ptrdiff_t>(target.size()));
            }
        }
        return result;
    }

    /// Common shape of `a` and `b` under numpy broadcasting rules.
    inline shape_t broadcast_shapes(const shape_t& a, const shape_t& b, std::string_view where) {
        const std::size_t rank = std::max(a.size(), b.size());
        shape_t result(rank, 1);
        for (std::size_t k = 1; k <= rank; ++k) {   // k-th dimension from the end
            const std::size_t ea = k <= a.size() ? a[a.size() - k] : 1;
            const std::size_t eb = k <= b.size() ? b[b.size() - k] : 1;
            if (ea != eb && ea != 1 && eb != 1) {
                log::raise<log::code::broadcast_shapes>(where, shape_text(a), shape_text(b), ea, eb, k);
            }
            result[rank - k] = ea == 1 ? eb : ea;
        }
        return result;
    }
}
