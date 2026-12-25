#pragma once

#include <cstddef>
#include <optional>
#include <span>
#include <string_view>

#include <cognitive/geometry/geometry.hpp>
#include <cognitive/geometry/validate.hpp>

/**
 * @file reshape.hpp
 * @brief reshape / flatten as views: they never copy.
 *
 * A reshape is a view only when the new shape can be walked with the existing
 * strides (always true for contiguous data, often true for slices and
 * transposes). When it cannot, the call fails and names the way out:
 * `t.copy().reshape(...)`.
 */

namespace cognitive::shape {
    using log::code;

    /// Resolves one `-1` against the element count and validates the sizes.
    inline shape_t resolve_shape(std::span<const std::ptrdiff_t> spec, std::size_t numel,
                                 std::string_view where) {
        const auto text = [&] {
            shape_t shown;
            for (auto v : spec) shown.push_back(static_cast<std::size_t>(v));
            return shape_text(shown);
        };
        shape_t out(spec.size());
        std::size_t known = 1;
        std::size_t inferred = spec.size();
        std::size_t inferred_count = 0;

        for (std::size_t i = 0; i < spec.size(); ++i) {
            if (spec[i] == -1) {
                inferred = i;
                ++inferred_count;
            } else if (spec[i] < 0) {
                log::raise<code::reshape_bad_size>(where, spec[i], i, text());
            } else {
                out[i] = static_cast<std::size_t>(spec[i]);
                known *= out[i];
            }
        }
        if (inferred_count > 1) log::raise<code::reshape_infer_multiple>(where, inferred_count, text());
        if (inferred_count == 1) {
            if (known == 0 || numel % known != 0) {
                log::raise<code::reshape_infer_divide>(where, text(), numel, known);
            }
            out[inferred] = numel / known;
        }
        return out;
    }

    /// Strides that let `target` walk the same elements as (shape, stride), if any.
    inline std::optional<shape_t> view_stride(const shape_t& shape, const shape_t& stride,
                                              const shape_t& target) {
        const std::size_t numel = numel_unchecked(shape);
        if (shape.empty()) return shape_t(target.size(), 1);
        if (numel == 0) {
            if (shape == target) return stride;
            shape_t out(target.size(), 1);
            for (std::size_t d = target.size(); d-- > 1;) {
                out[d - 1] = std::max<std::size_t>(target[d], 1) * out[d];
            }
            return out;
        }

        shape_t out(target.size());
        auto view_d = static_cast<std::ptrdiff_t>(target.size()) - 1;
        std::size_t chunk_stride = stride.back();
        std::size_t tensor_numel = 1, view_numel = 1;

        for (auto d = static_cast<std::ptrdiff_t>(shape.size()) - 1; d >= 0; --d) {
            const auto ud = static_cast<std::size_t>(d);
            tensor_numel *= shape[ud];
            // A chunk ends where the old strides stop being contiguous.
            if (d == 0 || (shape[ud - 1] != 1 && stride[ud - 1] != tensor_numel * chunk_stride)) {
                while (view_d >= 0 &&
                       (view_numel < tensor_numel || target[static_cast<std::size_t>(view_d)] == 1)) {
                    out[static_cast<std::size_t>(view_d)] = view_numel * chunk_stride;
                    view_numel *= target[static_cast<std::size_t>(view_d)];
                    --view_d;
                }
                if (view_numel != tensor_numel) return std::nullopt;
                if (d > 0) {
                    chunk_stride = stride[ud - 1];
                    tensor_numel = view_numel = 1;
                }
            }
        }
        if (view_d != -1) return std::nullopt;
        return out;
    }

    /// `reshape`: new shape (one `-1` allowed) over the same elements.
    inline geometry reshape(const geometry& g, std::span<const std::ptrdiff_t> spec,
                            std::string_view where) {
        const std::size_t numel = numel_unchecked(g.shape);
        shape_t target = resolve_shape(spec, numel, where);
        const std::size_t wanted = checked_numel(target, where);
        if (wanted != numel) {
            log::raise<code::reshape_size>(where, shape_text(g.shape), numel, shape_text(target), wanted);
        }
        auto stride = view_stride(g.shape, g.stride, target);
        if (!stride) {
            log::raise<code::reshape_not_view>(where, shape_text(g.shape), shape_text(g.stride),
                                               shape_text(target));
        }
        return {std::move(target), std::move(*stride), g.offset};
    }

    /// Dimensions `start..end` merged into one (a 0-d tensor becomes 1-d).
    inline geometry flatten(const geometry& g, std::ptrdiff_t start, std::ptrdiff_t end,
                            std::string_view where) {
        if (g.shape.empty()) {
            const std::ptrdiff_t one = 1;
            return reshape(g, {&one, 1}, where);
        }
        const std::size_t s = normalize_dim(start, g.shape.size(), where);
        const std::size_t e = normalize_dim(end, g.shape.size(), where);
        if (s > e) log::raise<code::flatten_order>(where, s, e);

        std::vector<std::ptrdiff_t> spec(g.shape.begin(), g.shape.begin() + static_cast<std::ptrdiff_t>(s));
        std::size_t merged = 1;
        for (std::size_t d = s; d <= e; ++d) merged *= g.shape[d];
        spec.push_back(static_cast<std::ptrdiff_t>(merged));
        spec.insert(spec.end(), g.shape.begin() + static_cast<std::ptrdiff_t>(e) + 1, g.shape.end());
        return reshape(g, spec, where);
    }
}
