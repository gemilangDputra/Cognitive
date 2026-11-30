#pragma once

#include <array>
#include <cstdlib>

#include <cognitive/autograd/record.hpp>
#include <cognitive/log/report.hpp>
#include <cognitive/tensor/declaration.hpp>

/**
 * @file diag.hpp
 * @brief `eye(n, m, k)`, `diag(values, k)` and `diag(tensor, k)`.
 *
 * `diagonal(k)` itself is a view (views.hpp); `eye` and the 2-d `diag` are
 * built on it, so they work for any layout and any element type that has a
 * zero (`T{}`) and a one (`T{1}`) / only a zero for `diag`.
 */

namespace cognitive {
    template<typename T>
    tensor<T> tensor<T>::eye(std::size_t n, std::size_t m, std::ptrdiff_t k, cognitive::layout lay)
        requires requires { T{1}; T{}; }
    {
        tensor result = zeros({n, m}, lay);
        result.diagonal(k).fill(T{1});
        return result;
    }

    template<typename T>
    tensor<T> tensor<T>::eye(std::size_t n, std::size_t m, std::ptrdiff_t k, autograd::requires_grad_t,
                             cognitive::layout lay)
        requires requires { T{1}; T{}; }
    {
        tensor result = eye(n, m, k, lay);
        result.init_leaf_grad();
        return result;
    }

    template<typename T>
    tensor<T> tensor<T>::diag(const tensor& v, std::ptrdiff_t k) {
        if (v.ndim() == 2) return v.diagonal(k).copy();
        if (v.ndim() != 1) log::raise<log::code::diag_ndim>("diag()", shape_text(v.shape()));

        const std::size_t n = v.size();
        const std::size_t shift = static_cast<std::size_t>(k < 0 ? -k : k);
        const std::size_t side = n + shift;
        tensor out = zeros({side, side});
        if (n > 0) {
            const auto in = v.request_read();
            auto write = out.request_write();
            const std::size_t step = v.stride()[0];
            for (std::size_t i = 0; i < n; ++i) {
                const std::size_t row = k >= 0 ? i : i + shift;
                const std::size_t col = k >= 0 ? i + shift : i;
                write.data()[row * side + col] = in.data()[v.offset() + i * step];
            }
        }

        if constexpr (autograd::differentiable<T>) {
            if (autograd::needs_graph(v)) {
                autograd::record(out, "Diag", std::array{&v}, [k](const tensor& g) {
                    autograd::grad_list<T> r;
                    r.emplace_back(g.diagonal(k).copy());
                    return r;
                });
            }
        }
        return out;
    }

    template<typename T>
    tensor<T> tensor<T>::diag(std::initializer_list<T> values, std::ptrdiff_t k) {
        return diag(from_flat({values.size()}, std::span<const T>(values.begin(), values.size())), k);
    }

    template<typename T>
    tensor<T> tensor<T>::diag(std::initializer_list<T> values, std::ptrdiff_t k, autograd::requires_grad_t) {
        tensor result = diag(values, k);
        result.init_leaf_grad();
        return result;
    }
}
