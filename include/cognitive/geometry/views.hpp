#pragma once

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <span>
#include <string_view>

#include <cognitive/geometry/geometry.hpp>
#include <cognitive/geometry/slice.hpp>
#include <cognitive/geometry/broadcast.hpp>
#include <cognitive/geometry/validate.hpp>

/**
 * @file views.hpp
 * @brief View operations as pure functions `geometry -> geometry`.
 *
 * None of these touch elements or know the element type: a view is just a new
 * (shape, stride, offset) over the same storage. `tensor<T>` wraps them (and
 * attaches autograd), so the logic exists once and is compiled once.
 * `where` is the public API name used in error reports.
 */

namespace cognitive::shape {
    using log::code;

    namespace detail_views {
        inline void require_dims(const geometry& g, std::string_view where) {
            if (g.shape.empty()) log::raise<code::zero_dim_index>(where);
        }

        /// Restricts dimension `d` to `r` (offset only moves if something is left).
        inline geometry restrict_dim(geometry g, std::size_t d, const slice_range& r) {
            if (r.length > 0) g.offset += r.start * g.stride[d];
            g.shape[d] = r.length;
            g.stride[d] *= r.step;
            return g;
        }
    }

    /// Dimensions `dim0` and `dim1` swapped (negative dimensions allowed).
    inline geometry transpose(geometry g, std::ptrdiff_t dim0, std::ptrdiff_t dim1,
                              std::string_view where) {
        const std::size_t a = normalize_dim(dim0, g.shape.size(), where);
        const std::size_t b = normalize_dim(dim1, g.shape.size(), where);
        std::swap(g.shape[a], g.shape[b]);
        std::swap(g.stride[a], g.stride[b]);
        return g;
    }

    /// Dimensions reordered: result dimension `i` is input dimension `dims[i]`.
    inline geometry permute(const geometry& g, std::span<const std::ptrdiff_t> dims,
                            std::string_view where) {
        if (dims.size() != g.shape.size()) {
            log::raise<code::permute_count>(where, dims.size(), g.shape.size());
        }
        geometry out{shape_t(dims.size()), shape_t(dims.size()), g.offset};
        std::vector<bool> seen(dims.size(), false);
        for (std::size_t i = 0; i < dims.size(); ++i) {
            const std::size_t d = normalize_dim(dims[i], g.shape.size(), where);
            if (seen[d]) log::raise<code::permute_repeat>(where, d);
            seen[d] = true;
            out.shape[i] = g.shape[d];
            out.stride[i] = g.stride[d];
        }
        return out;
    }

    /// numpy-style `start:stop:step` along `dim` (clamped).
    inline geometry slice_dim(const geometry& g, std::ptrdiff_t dim, const cognitive::slice& range,
                              std::string_view where) {
        detail_views::require_dims(g, where);
        const std::size_t d = normalize_dim(dim, g.shape.size(), where);
        return detail_views::restrict_dim(g, d, resolve_slice(range, g.shape[d], where));
    }

    /// Strict `[begin, end)` along `dim`: out of range is an error.
    inline geometry slice_range_dim(const geometry& g, std::ptrdiff_t dim, std::size_t begin,
                                    std::size_t end, std::string_view where) {
        detail_views::require_dims(g, where);
        const std::size_t d = normalize_dim(dim, g.shape.size(), where);
        return detail_views::restrict_dim(g, d, resolve_range(begin, end, g.shape[d], d, where));
    }

    /// Index `index` along `dim`; that dimension disappears.
    inline geometry select(geometry g, std::ptrdiff_t dim, std::ptrdiff_t index,
                           std::string_view where) {
        detail_views::require_dims(g, where);
        const std::size_t d = normalize_dim(dim, g.shape.size(), where);
        const std::size_t i = normalize_index(index, g.shape[d], d, where);
        g.offset += i * g.stride[d];
        g.shape.erase(g.shape.begin() + static_cast<std::ptrdiff_t>(d));
        g.stride.erase(g.stride.begin() + static_cast<std::ptrdiff_t>(d));
        return g;
    }

    /// A new dimension of size 1 at position `dim` (negative counts from the new end).
    inline geometry unsqueeze(geometry g, std::ptrdiff_t dim, std::string_view where) {
        const auto rank = static_cast<std::ptrdiff_t>(g.shape.size());
        const std::ptrdiff_t wrapped = dim < 0 ? dim + rank + 1 : dim;
        if (wrapped < 0 || wrapped > rank) {
            log::raise<code::unsqueeze_range>(where, dim, g.shape.size(), -rank - 1, rank);
        }
        const auto d = static_cast<std::size_t>(wrapped);
        const std::size_t stride =
            d < g.shape.size() ? g.shape[d] * g.stride[d] : std::size_t{1};
        g.shape.insert(g.shape.begin() + wrapped, 1);
        g.stride.insert(g.stride.begin() + wrapped, stride);
        return g;
    }

    /// The `k`-th diagonal of a 2-d geometry as a 1-d view (`k > 0` above the main diagonal,
    /// `k < 0` below it). Its stride is the sum of the two strides; it may be empty.
    inline geometry diagonal(const geometry& g, std::ptrdiff_t k, std::string_view where) {
        if (g.shape.size() != 2) log::raise<code::diagonal_ndim>(where, shape_text(g.shape));
        const std::size_t rows = g.shape[0], cols = g.shape[1];
        const std::size_t shift = k >= 0 ? static_cast<std::size_t>(k) : static_cast<std::size_t>(-k);
        std::size_t length = 0;
        if (k >= 0) length = shift < cols ? std::min(rows, cols - shift) : 0;
        else        length = shift < rows ? std::min(rows - shift, cols) : 0;
        geometry out{{length}, {g.stride[0] + g.stride[1]}, g.offset};
        if (length > 0) out.offset += k >= 0 ? shift * g.stride[1] : shift * g.stride[0];
        return out;
    }

    /// Removes every dimension of size 1.
    inline geometry squeeze(const geometry& g) {
        geometry out{{}, {}, g.offset};
        for (std::size_t d = 0; d < g.shape.size(); ++d) {
            if (g.shape[d] != 1) {
                out.shape.push_back(g.shape[d]);
                out.stride.push_back(g.stride[d]);
            }
        }
        return out;
    }

    /// Removes dimension `dim` if it has size 1 (otherwise nothing changes).
    inline geometry squeeze(geometry g, std::ptrdiff_t dim, std::string_view where) {
        const std::size_t d = normalize_dim(dim, g.shape.size(), where);
        if (g.shape[d] == 1) {
            g.shape.erase(g.shape.begin() + static_cast<std::ptrdiff_t>(d));
            g.stride.erase(g.stride.begin() + static_cast<std::ptrdiff_t>(d));
        }
        return g;
    }

    /// The same elements seen with shape `target` (broadcasting, stride 0).
    inline geometry expand(const geometry& g, const shape_t& target, std::string_view where) {
        return {target, broadcast_stride(g.shape, g.stride, target, where), g.offset};
    }

    /// One argument of `t(...)`: an integer index or a slice.
    struct index_spec {
        bool is_slice = false;
        std::ptrdiff_t index = 0;
        cognitive::slice range{};
    };

    /// `t(i, slice, ...)`: one spec per leading dimension; integers remove
    /// their dimension, slices keep it, missing trailing dimensions are kept.
    inline geometry index_view(const geometry& g, std::span<const index_spec> specs,
                               std::string_view where) {
        if (specs.size() > g.shape.size()) {
            log::raise<code::too_many_indices>(where, specs.size(), shape_text(g.shape), g.shape.size());
        }
        geometry out{{}, {}, g.offset};
        bool empty = false;
        for (std::size_t d = 0; d < g.shape.size(); ++d) {
            if (d >= specs.size()) {
                out.shape.push_back(g.shape[d]);
                out.stride.push_back(g.stride[d]);
            } else if (specs[d].is_slice) {
                const auto r = resolve_slice(specs[d].range, g.shape[d], where);
                out.offset += r.start * g.stride[d];
                out.shape.push_back(r.length);
                out.stride.push_back(g.stride[d] * r.step);
                empty = empty || r.length == 0;
            } else {
                out.offset += normalize_index(specs[d].index, g.shape[d], d, where) * g.stride[d];
            }
        }
        if (empty) out.offset = g.offset;
        return out;
    }
}
