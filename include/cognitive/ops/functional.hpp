#pragma once

#include <concepts>
#include <cstddef>
#include <initializer_list>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include <cstdint>

#include <cognitive/ops/arg_extrema.hpp>
#include <cognitive/ops/dot.hpp>
#include <cognitive/ops/extrema.hpp>
#include <cognitive/ops/logical.hpp>
#include <cognitive/ops/matmul.hpp>
#include <cognitive/ops/norm.hpp>
#include <cognitive/ops/reduce.hpp>
#include <cognitive/tensor/core.hpp>

/**
 * @file functional.hpp
 * @brief Free-function forms of the tensor operations: `cognitive::min(t)`, `sum(t, 1)`, `transpose(t, 0, 1)`.
 *
 * Every member that has no free form elsewhere gets one here, so code can be
 * written either way:
 *
 *     t.max(1)            == cognitive::max(t, 1)
 *     t.transpose(0, 1)   == cognitive::transpose(t, 0, 1)
 *
 * Reductions: `sum mean max min all any`. Views: `transpose permute select
 * unsqueeze squeeze expand broadcast_to reshape flatten diagonal view` (they
 * keep the writability of their argument: a view of a non-const tensor stays
 * writable). Joins: `cat stack`. Copies: `copy detach`. Factories: `eye<T>(n)`, `diag(v, k)`.
 * `matmul`, `dot`, `add`, `maximum`, `clamp`, `abs`, ... are declared next to
 * their implementation and also take a backend (`matmul<backend::blas>(a, b)`).
 *
 * Not offered as free functions: `slice` (the name belongs to the `cognitive::slice`
 * struct, use `t.slice(...)`) and `log` (it is the report namespace; use `ln(t)`).
 */

namespace cognitive {
    namespace detail {
        template<class X> inline constexpr bool is_tensor_v = false;
        template<class T> inline constexpr bool is_tensor_v<tensor<T>> = true;
        template<class X> concept tensor_arg = is_tensor_v<std::remove_cvref_t<X>>;
    }

    // ---- reductions ----------------------------------------------------------
    template<typename T> requires properties::can_add<T>
    tensor<T> sum(const tensor<T>& t) { return t.sum(); }
    template<typename T> requires properties::can_add<T>
    tensor<T> sum(const tensor<T>& t, std::ptrdiff_t dim, bool keepdim = false) { return t.sum(dim, keepdim); }

    template<typename T> requires properties::can_mean<T>
    tensor<T> mean(const tensor<T>& t) { return t.mean(); }
    template<typename T> requires properties::can_mean<T>
    tensor<T> mean(const tensor<T>& t, std::ptrdiff_t dim, bool keepdim = false) { return t.mean(dim, keepdim); }

    template<typename T> requires properties::can_less<T>
    tensor<T> max(const tensor<T>& t) { return t.max(); }
    template<typename T> requires properties::can_less<T>
    tensor<T> max(const tensor<T>& t, std::ptrdiff_t dim, bool keepdim = false) { return t.max(dim, keepdim); }

    template<typename T> requires properties::can_less<T>
    tensor<T> min(const tensor<T>& t) { return t.min(); }
    template<typename T> requires properties::can_less<T>
    tensor<T> min(const tensor<T>& t, std::ptrdiff_t dim, bool keepdim = false) { return t.min(dim, keepdim); }

    template<typename T> requires properties::can_less<T>
    tensor<std::int64_t> argmax(const tensor<T>& t) { return t.argmax(); }
    template<typename T> requires properties::can_less<T>
    tensor<std::int64_t> argmax(const tensor<T>& t, std::ptrdiff_t dim, bool keepdim = false) { return t.argmax(dim, keepdim); }
    template<typename T> requires properties::can_less<T>
    tensor<std::int64_t> argmin(const tensor<T>& t) { return t.argmin(); }
    template<typename T> requires properties::can_less<T>
    tensor<std::int64_t> argmin(const tensor<T>& t, std::ptrdiff_t dim, bool keepdim = false) { return t.argmin(dim, keepdim); }

    /// p-norm (default 2) of everything or along `dim`; `length` is the Euclidean one, `distance` is `norm(a - b)`.
    template<typename T> requires properties::can_float_math<T>
    tensor<T> norm(const tensor<T>& t, double p = 2.0) { return t.norm(p); }
    template<typename T> requires properties::can_float_math<T>
    tensor<T> norm(const tensor<T>& t, double p, std::ptrdiff_t dim, bool keepdim = false) { return t.norm(p, dim, keepdim); }
    template<typename T> requires properties::can_float_math<T>
    tensor<T> length(const tensor<T>& t) { return t.length(); }
    template<typename T> requires properties::can_float_math<T>
    tensor<T> length(const tensor<T>& t, std::ptrdiff_t dim, bool keepdim = false) { return t.length(dim, keepdim); }
    template<typename T> requires properties::can_float_math<T>
    tensor<T> distance(const tensor<T>& a, const tensor<T>& b, double p = 2.0) { return a.distance(b, p); }
    template<typename T> requires properties::can_float_math<T>
    tensor<T> distance(const tensor<T>& a, const tensor<T>& b, double p, std::ptrdiff_t dim, bool keepdim = false) {
        return a.distance(b, p, dim, keepdim);
    }

    template<typename T> requires properties::truthy<T>
    bool all(const tensor<T>& t) { return t.all(); }
    template<typename T> requires properties::truthy<T>
    tensor<bool> all(const tensor<T>& t, std::ptrdiff_t dim, bool keepdim = false) { return t.all(dim, keepdim); }
    template<typename T> requires properties::truthy<T>
    bool any(const tensor<T>& t) { return t.any(); }
    template<typename T> requires properties::truthy<T>
    tensor<bool> any(const tensor<T>& t, std::ptrdiff_t dim, bool keepdim = false) { return t.any(dim, keepdim); }

    // ---- views (forwarding: the result keeps the argument's writability) ------
    template<detail::tensor_arg X>
    auto view(X&& t) { return std::forward<X>(t).view(); }
    template<detail::tensor_arg X>
    auto transpose(X&& t, std::ptrdiff_t dim0, std::ptrdiff_t dim1) { return std::forward<X>(t).transpose(dim0, dim1); }
    template<detail::tensor_arg X>
    auto permute(X&& t, std::span<const std::ptrdiff_t> dims) { return std::forward<X>(t).permute(dims); }
    template<detail::tensor_arg X>
    auto permute(X&& t, std::initializer_list<std::ptrdiff_t> dims) { return std::forward<X>(t).permute(dims); }
    template<detail::tensor_arg X>
    auto select(X&& t, std::ptrdiff_t dim, std::ptrdiff_t index) { return std::forward<X>(t).select(dim, index); }
    template<detail::tensor_arg X>
    auto unsqueeze(X&& t, std::ptrdiff_t dim) { return std::forward<X>(t).unsqueeze(dim); }
    template<detail::tensor_arg X>
    auto squeeze(X&& t) { return std::forward<X>(t).squeeze(); }
    template<detail::tensor_arg X>
    auto squeeze(X&& t, std::ptrdiff_t dim) { return std::forward<X>(t).squeeze(dim); }
    template<detail::tensor_arg X>
    auto expand(X&& t, const shape_t& target) { return std::forward<X>(t).expand(target); }
    template<detail::tensor_arg X>
    auto broadcast_to(X&& t, const shape_t& target) { return std::forward<X>(t).expand(target); }
    template<detail::tensor_arg X>
    auto reshape(X&& t, std::span<const std::ptrdiff_t> shape) { return std::forward<X>(t).reshape(shape); }
    template<detail::tensor_arg X>
    auto reshape(X&& t, std::initializer_list<std::ptrdiff_t> shape) { return std::forward<X>(t).reshape(shape); }
    template<detail::tensor_arg X>
    auto flatten(X&& t, std::ptrdiff_t start_dim = 0, std::ptrdiff_t end_dim = -1) {
        return std::forward<X>(t).flatten(start_dim, end_dim);
    }
    template<detail::tensor_arg X>
    auto diagonal(X&& t, std::ptrdiff_t k = 0) { return std::forward<X>(t).diagonal(k); }

    // ---- copies ---------------------------------------------------------------
    template<typename T>
    tensor<T> copy(const tensor<T>& t) { return t.copy(); }
    template<typename T>
    tensor<T> detach(const tensor<T>& t) { return t.detach(); }

    // ---- joins (new storage, autograd-aware) -------------------------------------
    // `cat` joins along an existing dimension, `stack` along a new one. The list may be a span, a vector
    // or a braced list: `cat({a, b}, 1)`, `stack(parts, 0)`. Members: `a.cat(b, 1)`, `a.stack(b, 0)`.
    template<typename T>
    tensor<T> cat(std::span<const tensor<T>> parts, std::ptrdiff_t dim = 0) { return detail::join<T>(parts, dim, false, "cat()"); }
    template<typename T>
    tensor<T> cat(const std::vector<tensor<T>>& parts, std::ptrdiff_t dim = 0) {
        return detail::join<T>(std::span<const tensor<T>>(parts), dim, false, "cat()");
    }
    template<typename T>
    tensor<T> cat(std::initializer_list<tensor<T>> parts, std::ptrdiff_t dim = 0) {
        return detail::join<T>(std::span<const tensor<T>>(parts.begin(), parts.size()), dim, false, "cat()");
    }
    template<typename T>
    tensor<T> stack(std::span<const tensor<T>> parts, std::ptrdiff_t dim = 0) { return detail::join<T>(parts, dim, true, "stack()"); }
    template<typename T>
    tensor<T> stack(const std::vector<tensor<T>>& parts, std::ptrdiff_t dim = 0) {
        return detail::join<T>(std::span<const tensor<T>>(parts), dim, true, "stack()");
    }
    template<typename T>
    tensor<T> stack(std::initializer_list<tensor<T>> parts, std::ptrdiff_t dim = 0) {
        return detail::join<T>(std::span<const tensor<T>>(parts.begin(), parts.size()), dim, true, "stack()");
    }

    // ---- factories --------------------------------------------------------------
    /// `eye<float>(3)`, `eye<float>(3, 4, 1)`: ones on the `k`-th diagonal.
    template<typename T> requires requires { T{1}; T{}; }
    tensor<T> eye(std::size_t n) { return tensor<T>::eye(n); }
    template<typename T> requires requires { T{1}; T{}; }
    tensor<T> eye(std::size_t n, std::size_t m, std::ptrdiff_t k = 0) { return tensor<T>::eye(n, m, k); }

    /// numpy `diag`: 1-d -> matrix with `v` on the `k`-th diagonal, 2-d -> that diagonal as a vector.
    template<typename T>
    tensor<T> diag(const tensor<T>& v, std::ptrdiff_t k = 0) { return tensor<T>::diag(v, k); }
}
