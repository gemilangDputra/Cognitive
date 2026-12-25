#pragma once

#include <algorithm>
#include <string>
#include <vector>

#include <cognitive/autograd/record.hpp>
#include <cognitive/kernel/native/accumulate.hpp>
#include <cognitive/geometry/views.hpp>
#include <cognitive/tensor/declaration.hpp>

/**
 * @file views.hpp
 * @brief view, transpose, permute, slice, select, unsqueeze, squeeze, diagonal, expand.
 *
 * Every view is `derive(fn)` where `fn` is a pure `geometry -> geometry`
 * function from geometry/views.hpp. `derive` builds the handle, checks that the
 * view stays inside the storage, and (when gradients are needed) records a
 * node whose backward applies the *same* `fn` to a zero tensor and adds the
 * incoming gradient into that view (so slices scatter, broadcasts sum, ...).
 */

namespace cognitive {
    template<typename T>
    template<class Fn>
    tensor<T> tensor<T>::derive_plain(const Fn& fn, bool read_only) const {
        require_storage("view()");
        geometry g = fn(geo_);

        const std::size_t end = extent_end(g);
        if (end > data_->size()) {
            log::raise<log::code::view_out_of_storage>("view()", shape_text(g.shape), shape_text(g.stride),
                                                       g.offset, end, data_->size());
        }
        return tensor(data_, std::move(g), layout_, read_only);
    }

    template<typename T>
    template<class Fn>
    tensor<T> tensor<T>::derive_graph(const Fn& fn, bool read_only, std::string_view name) const {
        tensor out = derive_plain(fn, read_only);
        if constexpr (autograd::differentiable<T>) {
            if (autograd::needs_graph(*this)) {
                autograd::record(out, std::string(name), std::array{this},
                    [fn, in_shape = geo_.shape](const tensor& grad) {
                        tensor z = zeros(in_shape);
                        detail::accumulate_into(z.derive_plain(fn, false), grad);
                        autograd::grad_list<T> result;
                        result.emplace_back(std::move(z));
                        return result;
                    });
            }
        }
        return out;
    }

    namespace detail {
        inline constexpr auto identity_geometry = [](const geometry& g) { return g; };
    }

    template<typename T>
    tensor<T> tensor<T>::view() { return derive(detail::identity_geometry, "View"); }
    template<typename T>
    tensor<T> tensor<T>::view() const { return derive(detail::identity_geometry, "View"); }
    template<typename T>
    tensor<T> tensor<T>::as_const() const { return derive_graph(detail::identity_geometry, true, "View"); }

    template<typename T>
    tensor<T> tensor<T>::transpose(std::ptrdiff_t d0, std::ptrdiff_t d1) {
        return derive([=](const geometry& g) { return shape::transpose(g, d0, d1, "transpose()"); }, "Transpose");
    }
    template<typename T>
    tensor<T> tensor<T>::transpose(std::ptrdiff_t d0, std::ptrdiff_t d1) const {
        return derive([=](const geometry& g) { return shape::transpose(g, d0, d1, "transpose()"); }, "Transpose");
    }

    template<typename T>
    tensor<T> tensor<T>::permute(std::span<const std::ptrdiff_t> dims) {
        return derive([order = std::vector<std::ptrdiff_t>(dims.begin(), dims.end())](const geometry& g) {
            return shape::permute(g, order, "permute()");
        }, "Permute");
    }
    template<typename T>
    tensor<T> tensor<T>::permute(std::span<const std::ptrdiff_t> dims) const {
        return derive([order = std::vector<std::ptrdiff_t>(dims.begin(), dims.end())](const geometry& g) {
            return shape::permute(g, order, "permute()");
        }, "Permute");
    }
    template<typename T>
    tensor<T> tensor<T>::permute(std::initializer_list<std::ptrdiff_t> dims) {
        return permute(std::span<const std::ptrdiff_t>(dims.begin(), dims.size()));
    }
    template<typename T>
    tensor<T> tensor<T>::permute(std::initializer_list<std::ptrdiff_t> dims) const {
        return permute(std::span<const std::ptrdiff_t>(dims.begin(), dims.size()));
    }

    template<typename T>
    tensor<T> tensor<T>::slice(std::ptrdiff_t dim, const cognitive::slice& range) {
        return derive([=](const geometry& g) { return shape::slice_dim(g, dim, range, "slice()"); }, "Slice");
    }
    template<typename T>
    tensor<T> tensor<T>::slice(std::ptrdiff_t dim, const cognitive::slice& range) const {
        return derive([=](const geometry& g) { return shape::slice_dim(g, dim, range, "slice()"); }, "Slice");
    }

    template<typename T>
    tensor<T> tensor<T>::slice(std::ptrdiff_t dim, std::size_t begin, std::size_t end) {
        return derive([=](const geometry& g) { return shape::slice_range_dim(g, dim, begin, end, "slice()"); },
                      "Slice");
    }
    template<typename T>
    tensor<T> tensor<T>::slice(std::ptrdiff_t dim, std::size_t begin, std::size_t end) const {
        return derive([=](const geometry& g) { return shape::slice_range_dim(g, dim, begin, end, "slice()"); },
                      "Slice");
    }

    template<typename T>
    tensor<T> tensor<T>::select(std::ptrdiff_t dim, std::ptrdiff_t index) {
        return derive([=](const geometry& g) { return shape::select(g, dim, index, "select()"); }, "Select");
    }
    template<typename T>
    tensor<T> tensor<T>::select(std::ptrdiff_t dim, std::ptrdiff_t index) const {
        return derive([=](const geometry& g) { return shape::select(g, dim, index, "select()"); }, "Select");
    }

    template<typename T>
    tensor<T> tensor<T>::unsqueeze(std::ptrdiff_t dim) {
        return derive([=](const geometry& g) { return shape::unsqueeze(g, dim, "unsqueeze()"); }, "Unsqueeze");
    }
    template<typename T>
    tensor<T> tensor<T>::unsqueeze(std::ptrdiff_t dim) const {
        return derive([=](const geometry& g) { return shape::unsqueeze(g, dim, "unsqueeze()"); }, "Unsqueeze");
    }

    template<typename T>
    tensor<T> tensor<T>::squeeze() {
        return derive([](const geometry& g) { return shape::squeeze(g); }, "Squeeze");
    }
    template<typename T>
    tensor<T> tensor<T>::squeeze() const {
        return derive([](const geometry& g) { return shape::squeeze(g); }, "Squeeze");
    }
    template<typename T>
    tensor<T> tensor<T>::squeeze(std::ptrdiff_t dim) {
        return derive([=](const geometry& g) { return shape::squeeze(g, dim, "squeeze()"); }, "Squeeze");
    }
    template<typename T>
    tensor<T> tensor<T>::squeeze(std::ptrdiff_t dim) const {
        return derive([=](const geometry& g) { return shape::squeeze(g, dim, "squeeze()"); }, "Squeeze");
    }

    template<typename T>
    tensor<T> tensor<T>::diagonal(std::ptrdiff_t k) {
        return derive([=](const geometry& g) { return shape::diagonal(g, k, "diagonal()"); }, "Diagonal");
    }
    template<typename T>
    tensor<T> tensor<T>::diagonal(std::ptrdiff_t k) const {
        return derive([=](const geometry& g) { return shape::diagonal(g, k, "diagonal()"); }, "Diagonal");
    }

    template<typename T>
    tensor<T> tensor<T>::expand(const shape_t& target) {
        return derive([target](const geometry& g) { return shape::expand(g, target, "expand()"); }, "Expand");
    }
    template<typename T>
    tensor<T> tensor<T>::expand(const shape_t& target) const {
        return derive([target](const geometry& g) { return shape::expand(g, target, "expand()"); }, "Expand");
    }
}
