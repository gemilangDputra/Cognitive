#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <initializer_list>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <cognitive/autograd/record.hpp>
#include <cognitive/geometry/text.hpp>
#include <cognitive/log/report.hpp>
#include <cognitive/geometry/validate.hpp>
#include <cognitive/tensor/declaration.hpp>
#include <cognitive/tensor/access.hpp>
#include <cognitive/tensor/constructors.hpp>
#include <cognitive/tensor/factories.hpp>
#include <cognitive/tensor/views.hpp>
#include <cognitive/tensor/copy.hpp>

/**
 * @file join.hpp
 * @brief `cat` (join along an existing dimension) and `stack` (join along a new one).
 *
 *     cat({a, b}, 1)        a {2, 3}, b {2, 4}  ->  {2, 7}
 *     stack({a, b}, 0)      a {2, 3}, b {2, 3}  ->  {2, 2, 3}
 *     a.cat(b, 1)           the same as cat({a, b}, 1)
 *     a.stack_(b, 0)        in place: the handle `a` becomes the result
 *
 * The result is a new tensor with its own storage (a join is not a view), in the layout of the first
 * tensor. The inputs are only read. Autograd: the gradient of each input is the slice of the output
 * gradient that came from it; inputs that need no gradient get none.
 *
 * The free functions (`cognitive::cat`, `cognitive::stack`) are in ops/functional.hpp and take a
 * `std::span`, a `std::vector` or a braced list. All of them call `detail::join` below.
 */

namespace cognitive::detail {
    /// Private door into the element copy (`tensor` befriends this struct).
    struct join_access {
        /// Copies `source` into the writable view `destination` (same shape).
        template<typename T>
        static void write(tensor<T> destination, const tensor<T>& source) { destination.copy_elements_from(source); }
    };

    /**
     * @brief The one implementation behind `cat` and `stack`.
     * @param stacking false: join along existing dimension `dim`; true: along a new dimension inserted at `dim`.
     * @param where    name used in error reports (`"cat()"`, `"stack()"`).
     */
    template<typename T>
    tensor<T> join(std::span<const tensor<T>> parts, std::ptrdiff_t dim, bool stacking, std::string_view where) {
        if (parts.empty()) log::raise<log::code::join_empty>(where);

        const tensor<T>& first = parts.front();
        const std::size_t rank = first.ndim();
        if (!stacking && rank == 0) log::raise<log::code::join_zero_dim>(where);

        // `stack` may insert at 0..rank, so it normalizes against rank + 1.
        const std::size_t d = shape::normalize_dim(dim, stacking ? rank + 1 : rank, where);

        // Every tensor must have the first one's rank and shape (`cat`: except along `d`).
        const std::string rule = stacking ? std::string("in every dimension")
                                          : std::string("in every dimension except ") + std::to_string(d);
        std::size_t joined = 0;   // `cat`: the total extent along `d`
        for (std::size_t i = 0; i < parts.size(); ++i) {
            const tensor<T>& part = parts[i];
            if (part.ndim() != rank) log::raise<log::code::join_ndim>(where, i, part.ndim(), rank);
            for (std::size_t k = 0; k < rank; ++k) {
                if (part.shape()[k] != first.shape()[k] && (stacking || k != d)) {
                    log::raise<log::code::join_shape>(where, i, shape_text(part.shape()), shape_text(first.shape()), rule);
                }
            }
            if (!stacking) joined += part.shape()[d];
        }

        shape_t out_shape = first.shape();
        if (stacking) out_shape.insert(out_shape.begin() + static_cast<std::ptrdiff_t>(d), parts.size());
        else out_shape[d] = joined;
        shape::checked_numel(out_shape, where);   // reports an overflowing shape

        tensor<T> out = tensor<T>::empty(out_shape, first.layout());

        // Extent of each input along the joined dimension (1 for `stack`), used by the copy and the backward.
        std::vector<std::size_t> extent(parts.size(), 1);
        if (!stacking) {
            for (std::size_t i = 0; i < parts.size(); ++i) extent[i] = parts[i].shape()[d];
        }

        if (out.size() > 0) {
            std::size_t at = 0;
            for (std::size_t i = 0; i < parts.size(); ++i) {
                if (parts[i].size() > 0) {
                    join_access::write(stacking ? out.select(static_cast<std::ptrdiff_t>(d), static_cast<std::ptrdiff_t>(i))
                                                : out.slice(static_cast<std::ptrdiff_t>(d), at, at + extent[i]),
                                       parts[i]);
                }
                at += extent[i];
            }
        }

        if constexpr (autograd::differentiable<T>) {
            if (autograd::needs_graph(parts)) {
                std::vector<const tensor<T>*> inputs;
                std::vector<char> needs;
                inputs.reserve(parts.size());
                needs.reserve(parts.size());
                for (const tensor<T>& part : parts) {
                    inputs.push_back(&part);
                    needs.push_back(part.requires_grad() ? 1 : 0);
                }
                autograd::record(out, stacking ? "Stack" : "Cat", std::span<const tensor<T>* const>(inputs),
                    [d, stacking, extent = std::move(extent), needs = std::move(needs)](const tensor<T>& grad) {
                        autograd::grad_list<T> r;
                        r.reserve(extent.size());
                        std::size_t from = 0;
                        for (std::size_t i = 0; i < extent.size(); ++i) {
                            if (!needs[i]) {
                                r.emplace_back(std::nullopt);
                            } else if (stacking) {
                                r.emplace_back(grad.select(static_cast<std::ptrdiff_t>(d), static_cast<std::ptrdiff_t>(i)).copy());
                            } else if (extent[i] == 0) {
                                shape_t empty_shape = grad.shape();   // this input contributed no elements
                                empty_shape[d] = 0;
                                r.emplace_back(tensor<T>::zeros(empty_shape));
                            } else {
                                r.emplace_back(grad.slice(static_cast<std::ptrdiff_t>(d), from, from + extent[i]).copy());
                            }
                            from += extent[i];
                        }
                        return r;
                    });
            }
        }
        return out;
    }
}

namespace cognitive {
    template<typename T>
    tensor<T> tensor<T>::cat(const tensor& other, std::ptrdiff_t dim) const {
        const std::array<tensor, 2> parts{*this, other};
        return detail::join<T>(parts, dim, false, "cat()");
    }

    template<typename T>
    tensor<T> tensor<T>::cat(std::span<const tensor> others, std::ptrdiff_t dim) const {
        std::vector<tensor> parts;
        parts.reserve(others.size() + 1);
        parts.push_back(*this);
        parts.insert(parts.end(), others.begin(), others.end());
        return detail::join<T>(parts, dim, false, "cat()");
    }

    template<typename T>
    tensor<T> tensor<T>::cat(std::initializer_list<tensor> others, std::ptrdiff_t dim) const {
        return cat(std::span<const tensor>(others.begin(), others.size()), dim);
    }

    template<typename T>
    tensor<T> tensor<T>::stack(const tensor& other, std::ptrdiff_t dim) const {
        const std::array<tensor, 2> parts{*this, other};
        return detail::join<T>(parts, dim, true, "stack()");
    }

    template<typename T>
    tensor<T> tensor<T>::stack(std::span<const tensor> others, std::ptrdiff_t dim) const {
        std::vector<tensor> parts;
        parts.reserve(others.size() + 1);
        parts.push_back(*this);
        parts.insert(parts.end(), others.begin(), others.end());
        return detail::join<T>(parts, dim, true, "stack()");
    }

    template<typename T>
    tensor<T> tensor<T>::stack(std::initializer_list<tensor> others, std::ptrdiff_t dim) const {
        return stack(std::span<const tensor>(others.begin(), others.size()), dim);
    }

    template<typename T>
    tensor<T>& tensor<T>::cat_(const tensor& other, std::ptrdiff_t dim) { return *this = cat(other, dim); }
    template<typename T>
    tensor<T>& tensor<T>::cat_(std::span<const tensor> others, std::ptrdiff_t dim) { return *this = cat(others, dim); }
    template<typename T>
    tensor<T>& tensor<T>::cat_(std::initializer_list<tensor> others, std::ptrdiff_t dim) { return *this = cat(others, dim); }
    template<typename T>
    tensor<T>& tensor<T>::stack_(const tensor& other, std::ptrdiff_t dim) { return *this = stack(other, dim); }
    template<typename T>
    tensor<T>& tensor<T>::stack_(std::span<const tensor> others, std::ptrdiff_t dim) { return *this = stack(others, dim); }
    template<typename T>
    tensor<T>& tensor<T>::stack_(std::initializer_list<tensor> others, std::ptrdiff_t dim) { return *this = stack(others, dim); }
}
