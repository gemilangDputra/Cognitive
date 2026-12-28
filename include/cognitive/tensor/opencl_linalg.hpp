#pragma once

/**
 * @file tensor/opencl_linalg.hpp
 * @brief Linear algebra of the OpenCL tensor: the functions of the CPU tensor, computed on the device.
 *
 *     cognitive::solve(a, b)   a.solve(b)     inv, det, trace, rank, cond, lstsq
 *     cognitive::qr(a)         a.qr()         lu, cholesky, svd, eigh, eigvalsh
 *
 * The matrices are the last two dimensions, leading dimensions are a batch, results have the shapes, errors
 * and gradients of the CPU tensor (ops/linalg.hpp and its neighbours). Elements are float or double.
 * A backend is accepted and ignored. `eig`, `eigvals` and `schur` are hybrid: the Hessenberg reduction runs on
 * the device, the QR iteration on the host. `eig` / `eigvals` return host tensors. Included by
 * tensor/tensor_opencl.hpp.
 */

// Empty in builds without OpenCL, so the header still compiles on its own.
#include <cognitive/config.hpp>
#if COGNITIVE_HAS_OPENCL

#include <cognitive/tensor/tensor_opencl.hpp>
#include <cognitive/kernel/impl/linalg_opencl.hpp>
#include <cognitive/ops/eigenvalues.hpp>
#include <cognitive/ops/factorizations.hpp>
#include <cognitive/ops/linalg.hpp>
#include <cognitive/ops/lstsq.hpp>
#include <cognitive/ops/matrix_properties.hpp>

namespace cognitive {
    template<typename T>
    auto tensor<T, device::kind::opencl>::inv() const -> tensor
        requires std::is_floating_point_v<T> {
        return cognitive::inv(*this);
    }
    template<typename T>
    auto tensor<T, device::kind::opencl>::det() const -> tensor
        requires std::is_floating_point_v<T> {
        return cognitive::det(*this);
    }
    template<typename T>
    auto tensor<T, device::kind::opencl>::cond() const -> tensor
        requires std::is_floating_point_v<T> {
        return cognitive::cond(*this);
    }
    template<typename T>
    auto tensor<T, device::kind::opencl>::cholesky() const -> tensor
        requires std::is_floating_point_v<T> {
        return cognitive::cholesky(*this);
    }
    template<typename T>
    auto tensor<T, device::kind::opencl>::eigvalsh() const -> tensor
        requires std::is_floating_point_v<T> {
        return cognitive::eigvalsh(*this);
    }
    template<typename T>
    auto tensor<T, device::kind::opencl>::eig() const -> eig_result<T>
        requires std::is_floating_point_v<T> {
        return cognitive::eig(*this);
    }
    template<typename T>
    auto tensor<T, device::kind::opencl>::eigvals() const -> cognitive::tensor<std::complex<T>>
        requires std::is_floating_point_v<T> {
        return cognitive::eigvals(*this);
    }
    template<typename T>
    auto tensor<T, device::kind::opencl>::schur() const -> schur_result<T, device::kind::opencl>
        requires std::is_floating_point_v<T> {
        return cognitive::schur(*this);
    }
    template<typename T>
    auto tensor<T, device::kind::opencl>::solve(const tensor& b) const -> tensor
        requires std::is_floating_point_v<T> {
        return cognitive::solve(*this, b);
    }
    template<typename T>
    auto tensor<T, device::kind::opencl>::qr() const -> qr_result<T, device::kind::opencl>
        requires std::is_floating_point_v<T> {
        return cognitive::qr(*this);
    }
    template<typename T>
    auto tensor<T, device::kind::opencl>::lu() const -> lu_result<T, device::kind::opencl>
        requires std::is_floating_point_v<T> {
        return cognitive::lu(*this);
    }
    template<typename T>
    auto tensor<T, device::kind::opencl>::svd() const -> svd_result<T, device::kind::opencl>
        requires std::is_floating_point_v<T> {
        return cognitive::svd(*this);
    }
    template<typename T>
    auto tensor<T, device::kind::opencl>::eigh() const -> eigh_result<T, device::kind::opencl>
        requires std::is_floating_point_v<T> {
        return cognitive::eigh(*this);
    }
    template<typename T>
    auto tensor<T, device::kind::opencl>::lstsq(const tensor& b) const -> lstsq_result<T, device::kind::opencl>
        requires std::is_floating_point_v<T> {
        return cognitive::lstsq(*this, b);
    }
    template<typename T>
    auto tensor<T, device::kind::opencl>::rank() const -> index_type
        requires std::is_floating_point_v<T> {
        return cognitive::rank(*this);
    }
    template<typename T>
    auto tensor<T, device::kind::opencl>::rank(const T& tolerance) const -> index_type
        requires std::is_floating_point_v<T> {
        return cognitive::rank(*this, tolerance);
    }
    template<typename T>
    auto tensor<T, device::kind::opencl>::trace() const -> tensor {
        return cognitive::trace(*this);
    }
}
#endif
