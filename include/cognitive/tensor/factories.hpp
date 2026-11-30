#pragma once

#include <cognitive/tensor/declaration.hpp>

/**
 * @file factories.hpp
 * @brief Constant-filled factories: empty, full, zeros, ones, eye, from_flat, *_like.
 */

namespace cognitive {
    template<typename T>
    tensor<T> tensor<T>::empty(shape_t shape, cognitive::layout lay) {
        return tensor(detail::uninitialized_tag{}, std::move(shape), lay);
    }

    template<typename T>
    tensor<T> tensor<T>::empty(shape_t shape, autograd::requires_grad_t, cognitive::layout lay) {
        tensor result = empty(std::move(shape), lay);
        result.init_leaf_grad();
        return result;
    }

    template<typename T>
    tensor<T> tensor<T>::full(shape_t shape, const T& value, cognitive::layout lay) {
        tensor result = empty(std::move(shape), lay);
        result.fill(value);
        return result;
    }

    template<typename T>
    tensor<T> tensor<T>::full(shape_t shape, const T& value, autograd::requires_grad_t,
                              cognitive::layout lay) {
        tensor result = full(std::move(shape), value, lay);
        result.init_leaf_grad();
        return result;
    }

    template<typename T>
    tensor<T> tensor<T>::zeros(shape_t shape, cognitive::layout lay) {
        return full(std::move(shape), T{}, lay);   // T{} is 0 for numbers
    }

    template<typename T>
    tensor<T> tensor<T>::zeros(shape_t shape, autograd::requires_grad_t, cognitive::layout lay) {
        return full(std::move(shape), T{}, autograd::requires_grad, lay);
    }

    template<typename T>
    tensor<T> tensor<T>::ones(shape_t shape, cognitive::layout lay) {
        return full(std::move(shape), T{1}, lay);
    }

    template<typename T>
    tensor<T> tensor<T>::ones(shape_t shape, autograd::requires_grad_t, cognitive::layout lay) {
        return full(std::move(shape), T{1}, autograd::requires_grad, lay);
    }

    template<typename T>
    tensor<T> tensor<T>::empty_like(const tensor& other) { return empty(other.shape(), other.layout()); }

    template<typename T>
    tensor<T> tensor<T>::zeros_like(const tensor& other) { return zeros(other.shape(), other.layout()); }

    template<typename T>
    tensor<T> tensor<T>::ones_like(const tensor& other) { return ones(other.shape(), other.layout()); }

    template<typename T>
    tensor<T> tensor<T>::full_like(const tensor& other, const T& value) {
        return full(other.shape(), value, other.layout());
    }

    template<typename T>
    tensor<T> tensor<T>::empty_like(const tensor& other, autograd::requires_grad_t) {
        return empty(other.shape(), autograd::requires_grad, other.layout());
    }

    template<typename T>
    tensor<T> tensor<T>::zeros_like(const tensor& other, autograd::requires_grad_t) {
        return zeros(other.shape(), autograd::requires_grad, other.layout());
    }

    template<typename T>
    tensor<T> tensor<T>::ones_like(const tensor& other, autograd::requires_grad_t) {
        return ones(other.shape(), autograd::requires_grad, other.layout());
    }

    template<typename T>
    tensor<T> tensor<T>::full_like(const tensor& other, const T& value, autograd::requires_grad_t) {
        return full(other.shape(), value, autograd::requires_grad, other.layout());
    }

    template<typename T>
    tensor<T> tensor<T>::eye(std::size_t n, std::size_t m)
        requires requires { T{1}; T{}; }
    {
        if (m == static_cast<std::size_t>(-1)) m = n;
        tensor result = zeros({n, m});
        auto access = result.request_write();
        for (std::size_t i = 0; i < n && i < m; ++i) access.data()[i * m + i] = T{1};
        return result;
    }

    template<typename T>
    tensor<T> tensor<T>::eye(std::size_t n, autograd::requires_grad_t)
        requires requires { T{1}; T{}; }
    {
        tensor result = eye(n);
        result.init_leaf_grad();
        return result;
    }

    template<typename T>
    tensor<T> tensor<T>::eye(std::size_t n, std::size_t m, autograd::requires_grad_t)
        requires requires { T{1}; T{}; }
    {
        tensor result = eye(n, m);
        result.init_leaf_grad();
        return result;
    }

    template<typename T>
    tensor<T> tensor<T>::from_flat(shape_t shape, std::span<const T> values, autograd::requires_grad_t,
                                   cognitive::layout lay) {
        tensor result(detail::flat_tag{}, std::move(shape), values, lay);
        result.init_leaf_grad();
        return result;
    }

    template<typename T>
    tensor<T> tensor<T>::from_flat(shape_t shape, std::span<const T> values, cognitive::layout lay) {
        return tensor(detail::flat_tag{}, std::move(shape), values, lay);
    }
}
