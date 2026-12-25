#pragma once

#include <cstddef>

#include <cognitive/tensor/definition.hpp>
#include <cognitive/geometry/layout.hpp>

namespace cognitive {
    /**
     * @brief Where the elements of a tensor are: shape, strides, first element.
     *
     * Every view operation is a pure function `geometry -> geometry`
     * (see geometry/views.hpp), which is what makes views independent of the
     * element type and cheap to compile.
     */
    struct geometry {
        shape_t shape;
        shape_t stride;
        std::size_t offset = 0;

        friend bool operator==(const geometry&, const geometry&) = default;
    };

    /// Product of the extents (no overflow check: see `shape::checked_numel`).
    constexpr std::size_t numel_unchecked(const shape_t& shape) noexcept {
        std::size_t count = 1;
        for (std::size_t extent : shape) count *= extent;
        return count;
    }

    /// Strides of a densely packed array with the given layout.
    inline shape_t contiguous_stride(const shape_t& shape, layout lay) {
        shape_t stride(shape.size());
        std::size_t running = 1;
        const std::size_t rank = shape.size();
        for (std::size_t k = 0; k < rank; ++k) {
            // Row-major: the last dimension is contiguous; column-major: the first.
            const std::size_t d = lay == layout::row_major ? rank - 1 - k : k;
            stride[d] = running;
            running *= shape[d];
        }
        return stride;
    }

    /// One past the highest storage index this geometry can reach (0 if empty).
    inline std::size_t extent_end(const geometry& g) noexcept {
        if (numel_unchecked(g.shape) == 0) return 0;
        std::size_t last = g.offset;
        for (std::size_t d = 0; d < g.shape.size(); ++d) last += (g.shape[d] - 1) * g.stride[d];
        return last + 1;
    }
}
