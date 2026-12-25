#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <string_view>

#include <cognitive/tensor/definition.hpp>
#include <cognitive/geometry/slice.hpp>
#include <cognitive/geometry/text.hpp>
#include <cognitive/log/report.hpp>

/**
 * @file validate.hpp
 * @brief Argument validation: dimensions, indices, counts, slices.
 *
 * Each function checks one kind of argument, reports a failure through the
 * log catalog and returns the normalised value.
 */

namespace cognitive::shape {
    using log::code;

    /// A dimension, negative counting from the end -> `[0, ndim)`.
    inline std::size_t normalize_dim(std::ptrdiff_t dim, std::size_t ndim, std::string_view where) {
        const auto rank = static_cast<std::ptrdiff_t>(ndim);
        const std::ptrdiff_t wrapped = dim < 0 ? dim + rank : dim;
        if (wrapped < 0 || wrapped >= rank) {
            log::raise<code::dim_out_of_range>(where, dim, ndim, -rank, rank - 1);
        }
        return static_cast<std::size_t>(wrapped);
    }

    /// An index along `dim`, negative counting from the end -> `[0, extent)`.
    inline std::size_t normalize_index(std::ptrdiff_t index, std::size_t extent,
                                       std::size_t dim, std::string_view where) {
        const auto size = static_cast<std::ptrdiff_t>(extent);
        const std::ptrdiff_t wrapped = index < 0 ? index + size : index;
        if (wrapped < 0 || wrapped >= size) {
            if (extent == 0) log::raise<code::index_empty_dim>(where, index, dim);
            log::raise<code::index_out_of_range>(where, index, dim, extent, extent, extent - 1);
        }
        return static_cast<std::size_t>(wrapped);
    }

    inline void require_index_count(std::size_t given, const shape_t& shape, std::string_view where) {
        if (given != shape.size()) {
            log::raise<code::index_count>(where, shape.size(), shape_text(shape), given);
        }
    }

    /// Product of the extents, failing instead of overflowing.
    inline std::size_t checked_numel(const shape_t& shape, std::string_view where) {
        std::size_t count = 1;
        for (std::size_t extent : shape) {
            if (extent == 0) return 0;
            if (count > std::numeric_limits<std::size_t>::max() / extent) {
                log::raise<code::shape_overflow>(where, shape_text(shape));
            }
            count *= extent;
        }
        return count;
    }

    inline void require_value_count(std::size_t values, const shape_t& shape, std::string_view where) {
        const std::size_t expected = checked_numel(shape, where);
        if (values != expected) log::raise<code::value_count>(where, shape_text(shape), expected, values);
    }

    /// A slice resolved against one dimension.
    struct slice_range {
        std::size_t start;
        std::size_t length;
        std::size_t step;
    };

    /// numpy rules: negative values count from the end, out-of-range values clamp.
    inline slice_range resolve_slice(const cognitive::slice& s, std::size_t extent, std::string_view where) {
        if (s.step < 1) log::raise<code::slice_step>(where, s.step);

        const auto size = static_cast<std::ptrdiff_t>(extent);
        const auto clamp = [size](std::ptrdiff_t v) {
            return std::clamp<std::ptrdiff_t>(v < 0 ? v + size : v, 0, size);
        };
        const std::ptrdiff_t start = clamp(s.start);
        const std::ptrdiff_t stop = clamp(s.stop);
        const std::size_t length =
            start >= stop ? 0 : static_cast<std::size_t>((stop - start + s.step - 1) / s.step);
        return {static_cast<std::size_t>(start), length, static_cast<std::size_t>(s.step)};
    }

    /// Strict `[begin, end)`: out of range is an error instead of being clamped.
    inline slice_range resolve_range(std::size_t begin, std::size_t end, std::size_t extent,
                                     std::size_t dim, std::string_view where) {
        if (begin > end || end > extent) log::raise<code::slice_range>(where, begin, end, dim, extent);
        return {begin, end - begin, 1};
    }
}
