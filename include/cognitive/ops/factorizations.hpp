#pragma once

#include <array>
#include <cstddef>
#include <string_view>

#include <cognitive/kernel/native/linalg_batch.hpp>
#include <cognitive/autograd/record.hpp>
#include <cognitive/ops/linalg.hpp>
#include <cognitive/backend/linalg_common.hpp>
#include <cognitive/ops/linalg_results.hpp>
#include <cognitive/ops/matmul.hpp>
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/kernel/impl/factorizations.hpp>

/**
 * @file factorizations.hpp
 * @brief `cholesky`, `qr` and `lu` of the matrices in the last two dimensions.
 *
 *     cholesky(a)   a.cholesky()   -> l                a = l l^T, a symmetric positive definite
 *     qr(a)         a.qr()         -> qr_result{q, r}  a = q r, q m x k with orthonormal columns, r k x n
 *     lu(a)         a.lu()         -> lu_result{p, l, u}  a = p l u, p m x m, l m x k, u k x n
 *
 * `k = min(m, n)`. Backends as for `solve` (`cholesky<backend::lapack>(a)`). `cholesky` carries a gradient,
 * `qr` and `lu` return tensors without a graph. The signs in `q` / `r` differ between backends.
 */

namespace cognitive {
    template<backend::selector B = backend::automatic, typename T, device::kind D> requires properties::can_float_math<T>
    tensor<T, D> cholesky(const tensor<T, D>& a) { return detail::cholesky_impl<B>(a, "cholesky()"); }

    template<backend::selector B = backend::automatic, typename T, device::kind D> requires properties::can_float_math<T>
    qr_result<T, D> qr(const tensor<T, D>& a) { return detail::qr_impl<B>(a, "qr()"); }

    template<backend::selector B = backend::automatic, typename T, device::kind D> requires properties::can_float_math<T>
    lu_result<T, D> lu(const tensor<T, D>& a) { return detail::lu_impl<B>(a, "lu()"); }

    template<typename T> tensor<T> tensor<T>::cholesky() const requires properties::can_float_math<T> { return cognitive::cholesky(*this); }
    template<typename T> qr_result<T> tensor<T>::qr() const requires properties::can_float_math<T> { return cognitive::qr(*this); }
    template<typename T> lu_result<T> tensor<T>::lu() const requires properties::can_float_math<T> { return cognitive::lu(*this); }
}
