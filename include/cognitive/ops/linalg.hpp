#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <string_view>
#include <vector>

#include <cognitive/kernel/native/linalg_batch.hpp>
#include <cognitive/autograd/record.hpp>
#include <cognitive/kernel/native/det_product.hpp>
#include <cognitive/kernel/native/elementwise.hpp>
#include <cognitive/backend/linalg_common.hpp>
#include <cognitive/ops/linalg_results.hpp>
#include <cognitive/ops/matmul.hpp>
#include <cognitive/tensor/paired_read.hpp>
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/geometry/validate.hpp>
#include <cognitive/tensor/core.hpp>
#include <cognitive/kernel/impl/linalg.hpp>

/**
 * @file linalg.hpp
 * @brief `solve`, `inv`, `det` and the reduced `svd`, with LAPACK and Eigen as accelerators.
 *
 *     cognitive::solve(a, b)    a.solve(b)      x with a x = b  (b: n x k, or a vector when a is 2-d)
 *     cognitive::inv(a)         a.inv()
 *     cognitive::det(a)         a.det()
 *     cognitive::svd(a)         a.svd()         -> svd_result{u, s, vh}, a = u * diag(s) * vh
 *     cognitive::solve<backend::lapack>(a, b)                   a named backend (strict)
 *
 * The matrices are the last two dimensions; any leading dimensions are a batch (`b` of `solve` must have the
 * same batch). `svd` is the reduced one: `u` is `m x k`, `s` has `k` values in descending order, `vh` is
 * `k x n`, `k = min(m, n)`, so `u` has orthonormal columns and `vh` orthonormal rows. The sign of a singular
 * vector pair is not unique and differs between backends; the values of `s` agree.
 *
 * Backends (float and double on the accelerators, any fractional type on native):
 *
 *   native      LU with partial pivoting, one-sided Jacobi SVD (kernel/native/linalg_native.hpp)
 *   lapack      getrf / getrs / gesdd (kernel/lapack/lapack.hpp), or an error if not compiled in
 *   eigen       PartialPivLU / BDCSVD (kernel/eigen/eigen_linalg.hpp), or an error if not compiled in
 *   automatic   LAPACK, then Eigen, for matrices of at least `backend::linalg_min_elements` entries and
 *               while they are switched on; otherwise native. Never an error because of a backend.
 *   blas, onednn   always an error: neither has linear algebra routines (BLAS and oneDNN only do the
 *                  products and element-wise work); LAPACK is the BLAS-family library that does
 *
 * Errors: a non-square matrix, a right-hand side that does not fit, and a singular matrix (an exactly
 * zero pivot) in `solve` / `inv`; `det` of a singular matrix is 0. Gradients: `solve` (to both operands),
 * `inv` and `det`; `svd` returns tensors without a graph. The backward pass of `det` needs `a` to be
 * invertible.
 *
 * OpenCL tensors (`float`, `double`) have the same operations, computed on the device
 * (tensor/opencl_linalg.hpp); a backend is accepted and ignored there.
 *
 * Value safety, the same for every backend: NaN or Inf in an input is an error (`linalg_non_finite`); a finite
 * input that gives a NaN or Inf result is an error (`linalg_result_not_finite`); a determinant that overflows
 * the element type, or that underflows to zero or a subnormal while no pivot is zero, is an error
 * (`det_out_of_range`). A determinant that is exactly 0 because a pivot is exactly 0 is a valid answer.
 */


namespace cognitive {
    template<backend::selector B = backend::automatic, typename T, device::kind D> requires properties::can_float_math<T>
    tensor<T, D> solve(const tensor<T, D>& a, const tensor<T, D>& b) { return detail::solve_impl<B>(a, b, "solve()"); }

    template<backend::selector B = backend::automatic, typename T, device::kind D> requires properties::can_float_math<T>
    tensor<T, D> inv(const tensor<T, D>& a) { return detail::inv_impl<B>(a, "inv()"); }

    template<backend::selector B = backend::automatic, typename T, device::kind D> requires properties::can_float_math<T>
    tensor<T, D> det(const tensor<T, D>& a) { return detail::det_impl<B>(a, "det()"); }

    template<backend::selector B = backend::automatic, typename T, device::kind D> requires properties::can_float_math<T>
    svd_result<T, D> svd(const tensor<T, D>& a) { return detail::svd_impl<B>(a, "svd()"); }

    template<typename T> tensor<T> tensor<T>::solve(const tensor& b) const requires properties::can_float_math<T> { return cognitive::solve(*this, b); }
    template<typename T> tensor<T> tensor<T>::inv() const requires properties::can_float_math<T> { return cognitive::inv(*this); }
    template<typename T> tensor<T> tensor<T>::det() const requires properties::can_float_math<T> { return cognitive::det(*this); }
    template<typename T> svd_result<T> tensor<T>::svd() const requires properties::can_float_math<T> { return cognitive::svd(*this); }
}
