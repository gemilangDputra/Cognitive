#pragma once

#include <cognitive/backend/tags.hpp>
#include <cognitive/ops/arithmetic.hpp>
#include <cognitive/ops/matmul.hpp>
#include <cognitive/tensor/declaration.hpp>

/**
 * @file dot.hpp
 * @brief `a.dot(b)` / `cognitive::dot(a, b)` / `cognitive::dot<backend::blas>(a, b)`: numpy `dot` up to 2 dimensions.
 *
 * 1-d . 1-d is the inner product (a 0-d tensor), 1-d / 2-d operands multiply
 * as matrices, a 0-d operand scales the other. Higher ranks are an error
 * (numpy's `dot` sums over other axes there; use `matmul` for batches).
 * It is `matmul` underneath, so the backend choice (BLAS `dot` / `gemv` /
 * `gemm`, oneDNN, native) and autograd come for free.
 */

namespace cognitive {
    /// `dot` on a named backend (`automatic` by default).
    template<backend::selector B = backend::automatic, typename T>
        requires (properties::can_add<T> && properties::can_mul<T>)
    tensor<T> dot(const tensor<T>& a, const tensor<T>& b) {
        if (a.ndim() == 0 || b.ndim() == 0) return multiply<B>(a, b);
        if (a.ndim() > 2 || b.ndim() > 2) {
            log::raise<log::code::dot_ndim>("dot()", shape_text(a.shape()), shape_text(b.shape()));
        }
        const std::size_t inner_a = a.shape().back();   // last dimension of a
        const std::size_t inner_b = b.shape()[0];       // first dimension of b (its only one if 1-d)
        if (inner_a != inner_b) {
            log::raise<log::code::dot_inner>("dot()", shape_text(a.shape()), shape_text(b.shape()), inner_a, inner_b);
        }
        return a.template matmul<B>(b);
    }

    template<typename T>
    tensor<T> tensor<T>::dot(const tensor& other) const
        requires (properties::can_add<T> && properties::can_mul<T>)
    {
        return cognitive::dot<backend::automatic>(*this, other);
    }
}
