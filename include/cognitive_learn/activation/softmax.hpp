#pragma once

/**
 * @file activation/softmax.hpp
 * @brief Softmax along one dimension: `softmax(x)_i = exp(x_i - m) / sum_j exp(x_j - m)`.
 *
 *     cognitive::learn::activation::softmax(x)                  the last dimension (default -1)
 *     cognitive::learn::activation::softmax(x, 1)               dimension 1
 *     cognitive::learn::activation::softmax<backend::onednn>(x, 1)    a named backend (strict)
 *
 * `m` is the maximum along that dimension, so large values do not overflow. The result has the
 * shape of `x` and sums to 1 along the dimension.
 *
 * Element type: a fractional number (same rule as `sqrt`). `float`, `double` and `long double`
 * use the standard functions, any other fractional type computes through `long double`.
 * Backends: oneDNN (softmax_forward) runs it on large packed `float` tensors under `automatic`,
 * the generic loop otherwise; `backend::native` is the generic loop. An explicit `backend::eigen`,
 * `blas` or `lapack` reports an error because those backends have no softmax kernel here.
 * Gradient: y * (g - sum(g * y)) along the dimension (y the output, g the incoming gradient).
 */

#include <array>
#include <concepts>
#include <cstddef>

#include <cognitive/autograd/record.hpp>
#include <cognitive/backend/selection.hpp>
#include <cognitive/geometry/validate.hpp>       // shape::normalize_dim
#include <cognitive/ops/arithmetic.hpp>          // subtract<B>, multiply<B>
#include <cognitive/ops/reduce.hpp>              // sum(dim, keepdim)
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/tensor/core.hpp>
#include <cognitive_learn/kernel/impl/softmax.hpp>
#include <cognitive_learn/module.hpp>

namespace cognitive::learn::activation {
    /// Softmax along dimension `dim` (negative counts from the end, default: the last one). The
    /// result has the same shape as `a` and sums to 1 along `dim`. oneDNN (softmax_forward) runs it
    /// on large packed `float` tensors under `automatic`; the explicit `<backend::onednn>` form
    /// reports an error when oneDNN cannot take the tensor.
    template<backend::selector B = backend::automatic, typename T> requires properties::can_float_math<T>
    tensor<T> softmax(const tensor<T>& a, std::ptrdiff_t dim = -1) {
        const std::size_t d = shape::normalize_dim(dim, a.ndim(), "softmax()");
        tensor<T> out = detail::softmax_apply<B>(a, d, "softmax()");

        if constexpr (autograd::differentiable<T>) {
            if (autograd::needs_graph(a)) {
                autograd::record(out, "Softmax", std::array{&a}, {&out}, [y = out.detach(), d](const tensor<T>& g) {
                    // the element-wise steps stay on the backend of the forward call; `sum` is always native
                    const tensor<T> gy = cognitive::detail::gradient_product<B>(g, y);
                    const tensor<T> total = gy.sum(static_cast<std::ptrdiff_t>(d), true);
                    autograd::grad_list<T> r;
                    if constexpr (std::same_as<B, backend::automatic>) {
                        r.emplace_back(y * (g - total));
                    } else {
                        const tensor<T> centered = cognitive::subtract<B>(cognitive::detail::packed(g), total);
                        r.emplace_back(cognitive::multiply<B>(y, centered));
                    }
                    return r;
                });
            }
        }
        return out;
    }
    
    /// OpenCL form. The backend argument is ignored.
    template<backend::selector B = backend::automatic, typename T> requires properties::can_float_math<T>
    tensor<T, device::kind::opencl> softmax(const tensor<T, device::kind::opencl>& a, std::ptrdiff_t dim = -1) {
        const auto d = static_cast<std::ptrdiff_t>(shape::normalize_dim(dim, a.ndim(), "softmax()"));
        tensor<T, device::kind::opencl> out = a.detach();
        if (a.size() != 0) {
            const tensor<T, device::kind::opencl> e = (a.detach() - a.detach().max(d, true)).exp();
            out = e / e.sum(d, true);
        }
        if (autograd::needs_graph(a)) {
            autograd::record(out, "Softmax", std::array{&a}, {&out}, [y = out.detach(), d](const tensor<T, device::kind::opencl>& g) {
                autograd::grad_list<T, device::kind::opencl> r;
                r.emplace_back(y * (g - (g * y).sum(d, true)));
                return r;
            });
        }
        return out;
    }
}
