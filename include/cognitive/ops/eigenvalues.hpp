#pragma once

#include <array>
#include <complex>
#include <concepts>
#include <cstddef>
#include <string_view>

#include <cognitive/autograd/record.hpp>
#include <cognitive/ops/arithmetic.hpp>
#include <cognitive/backend/linalg_common.hpp>
#include <cognitive/ops/linalg_results.hpp>
#include <cognitive/ops/matmul.hpp>
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/kernel/impl/eigenvalues.hpp>

/**
 * @file eigenvalues.hpp
 * @brief Eigenvalues, eigenvectors and the real Schur form of square matrices (last two dimensions).
 *
 *     eig(a)       a.eig()        -> eig_result{values, vectors}   general a; complex, in no particular order
 *     eigvals(a)   a.eigvals()    -> values                        complex
 *     eigh(a)      a.eigh()       -> eigh_result{values, vectors}  symmetric a; real, ascending
 *     eigvalsh(a)  a.eigvalsh()   -> values                        symmetric a; carries a gradient
 *     schur(a)     a.schur()      -> schur_result{t, z}            a = z t z^T, t quasi-upper-triangular
 *
 * Eigenvectors are the columns of `vectors`, with unit length. Backends as for `solve`. Only `eigvalsh` is
 * differentiable. On OpenCL tensors `eig` / `eigvals` return host tensors (OpenCL C has no complex type).
 * `eig` / `eigvals` need `float`, `double` or `long double`, because `std::complex<T>` is
 * only defined for those; the others take any fractional type on the native backend.
 */

namespace cognitive {
    template<backend::selector B = backend::automatic, std::floating_point T, device::kind D>
    eig_result<T> eig(const tensor<T, D>& a) { return detail::eig_impl<B>(a, "eig()"); }

    template<backend::selector B = backend::automatic, std::floating_point T, device::kind D>
    tensor<std::complex<T>> eigvals(const tensor<T, D>& a) { return detail::eig_impl<B>(a, "eigvals()").values; }

    template<backend::selector B = backend::automatic, typename T, device::kind D> requires properties::can_float_math<T>
    eigh_result<T, D> eigh(const tensor<T, D>& a) { return detail::eigh_impl<B>(a, "eigh()"); }

    template<backend::selector B = backend::automatic, typename T, device::kind D> requires properties::can_float_math<T>
    tensor<T, D> eigvalsh(const tensor<T, D>& a) { return detail::eigvalsh_impl<B>(a, "eigvalsh()"); }

    template<backend::selector B = backend::automatic, typename T, device::kind D> requires properties::can_float_math<T>
    schur_result<T, D> schur(const tensor<T, D>& a) { return detail::schur_impl<B>(a, "schur()"); }

    template<typename T> eig_result<T> tensor<T>::eig() const requires std::floating_point<T> { return cognitive::eig(*this); }
    template<typename T> tensor<std::complex<T>> tensor<T>::eigvals() const requires std::floating_point<T> { return cognitive::eigvals(*this); }
    template<typename T> eigh_result<T> tensor<T>::eigh() const requires properties::can_float_math<T> { return cognitive::eigh(*this); }
    template<typename T> tensor<T> tensor<T>::eigvalsh() const requires properties::can_float_math<T> { return cognitive::eigvalsh(*this); }
    template<typename T> schur_result<T> tensor<T>::schur() const requires properties::can_float_math<T> { return cognitive::schur(*this); }
}
