#pragma once

#include <utility>

#include <cognitive/tensor/declaration.hpp>

/**
 * @file inplace_views.hpp
 * @brief `transpose_`, `permute_`, `slice_`, `select_`, `unsqueeze_`, `squeeze_`,
 *        `expand_`, `broadcast_to_`, `reshape_`, `flatten_`, `diagonal_`, `as_const_`, `detach_`,
 *        (the in-place joins `cat_`, `stack_` are in join.hpp).
 *
 * A tensor is a handle (geometry + shared storage), so the in-place form of a
 * view operation replaces the geometry of *this* handle and nothing else:
 * `t.transpose_(0, 1)` is exactly `t = t.transpose(0, 1)`. No element is
 * touched, other handles on the same storage are unaffected, and the autograd
 * graph keeps working (the handle now carries the view's graph node). If the
 * operation fails, the handle is left unchanged.
 */

namespace cognitive {
    template<typename T>
    tensor<T>& tensor<T>::transpose_(std::ptrdiff_t dim0, std::ptrdiff_t dim1) { return *this = transpose(dim0, dim1); }
    template<typename T>
    tensor<T>& tensor<T>::permute_(std::span<const std::ptrdiff_t> dims) { return *this = permute(dims); }
    template<typename T>
    tensor<T>& tensor<T>::permute_(std::initializer_list<std::ptrdiff_t> dims) { return *this = permute(dims); }
    template<typename T>
    tensor<T>& tensor<T>::slice_(std::ptrdiff_t dim, const cognitive::slice& range) { return *this = slice(dim, range); }
    template<typename T>
    tensor<T>& tensor<T>::slice_(std::ptrdiff_t dim, std::size_t begin, std::size_t end) { return *this = slice(dim, begin, end); }
    template<typename T>
    tensor<T>& tensor<T>::select_(std::ptrdiff_t dim, std::ptrdiff_t index) { return *this = select(dim, index); }
    template<typename T>
    tensor<T>& tensor<T>::unsqueeze_(std::ptrdiff_t dim) { return *this = unsqueeze(dim); }
    template<typename T>
    tensor<T>& tensor<T>::squeeze_() { return *this = squeeze(); }
    template<typename T>
    tensor<T>& tensor<T>::squeeze_(std::ptrdiff_t dim) { return *this = squeeze(dim); }
    template<typename T>
    tensor<T>& tensor<T>::expand_(const shape_t& target) { return *this = expand(target); }
    template<typename T>
    tensor<T>& tensor<T>::reshape_(std::span<const std::ptrdiff_t> shape) { return *this = reshape(shape); }
    template<typename T>
    tensor<T>& tensor<T>::reshape_(std::initializer_list<std::ptrdiff_t> shape) { return *this = reshape(shape); }
    template<typename T>
    tensor<T>& tensor<T>::flatten_(std::ptrdiff_t start_dim, std::ptrdiff_t end_dim) { return *this = flatten(start_dim, end_dim); }
    template<typename T>
    tensor<T>& tensor<T>::diagonal_(std::ptrdiff_t k) { return *this = diagonal(k); }
    template<typename T>
    tensor<T>& tensor<T>::broadcast_to_(const shape_t& target) { return *this = expand(target); }
    template<typename T>
    tensor<T>& tensor<T>::as_const_() { return *this = as_const(); }
    template<typename T>
    tensor<T>& tensor<T>::detach_() { return *this = detach(); }

}
