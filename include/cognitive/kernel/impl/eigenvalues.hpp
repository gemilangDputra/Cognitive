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

/**
 * @file eigenvalues.hpp
 * @brief Implementation behind cognitive/ops/eigenvalues.hpp: validation, kernel calls, autograd.
 */

namespace cognitive::detail {
    template<typename T>
    void require_finite_complex(std::string_view where, const std::complex<T>* data, std::size_t per, std::size_t count) {
        // std::complex<T> is layout-compatible with T[2]
        require_finite_result(where, reinterpret_cast<const T*>(data), 2 * per, count);
    }

    template<backend::selector B, typename T>
    eigh_result<T> eigh_impl(const tensor<T>& a, std::string_view where) {
        const matrix_batch am = square_batch_of(a.shape(), where);
        const std::size_t n = am.rows;
        eigh_result<T> out{tensor<T>::zeros(batched(am.batch, {n})), tensor<T>::zeros(a.shape())};
        if (n == 0 || am.count == 0) return out;
        const tensor<T> pa = packed(a);
        batch_status status;
        {
            const auto in = pa.request_read();
            auto ww = out.values.request_write();
            auto wv = out.vectors.request_write();
            const T* A = in.data() + pa.offset();
            require_finite_input(where, A, n * n, am.count);
            require_symmetric(where, A, n, am.count);
            status = for_each_matrix<B, T>(where, n * n, am.count, [&](auto kernels, std::size_t k) {
                return kernels.eigh(n, A + k * n * n, ww.data() + k * n, wv.data() + k * n * n);
            });
            if (status.code == 0) {
                require_finite_result(where, ww.data(), n, am.count);
                require_finite_result(where, wv.data(), n * n, am.count);
            }
        }
        if (status.code != 0) log::raise<log::code::linalg_no_convergence>(where, status.matrix);
        return out;
    }

    template<backend::selector B, typename T, device::kind D>
    tensor<T, D> eigvalsh_impl(const tensor<T, D>& a, std::string_view where) {
        eigh_result<T, D> out = eigh_impl<B>(a, where);
        if constexpr (autograd::differentiable<T>) {
            if (autograd::needs_graph(a)) {
                autograd::record(out.values, "Eigvalsh", std::array{&a}, [v = out.vectors](const tensor<T, D>& g) {
                    // ga = v diag(g) v^T
                    const tensor<T, D> scaled = v * g.unsqueeze(static_cast<std::ptrdiff_t>(g.ndim()) - 1);
                    autograd::grad_list<T, D> r;
                    r.emplace_back(scaled.matmul(transpose_last(v)));
                    return r;
                });
            }
        }
        return out.values;
    }

    template<backend::selector B, typename T>
    eig_result<T> eig_impl(const tensor<T>& a, std::string_view where) {
        using C = std::complex<T>;
        const matrix_batch am = square_batch_of(a.shape(), where);
        const std::size_t n = am.rows;
        eig_result<T> out{tensor<C>::zeros(batched(am.batch, {n})), tensor<C>::zeros(a.shape())};
        if (n == 0 || am.count == 0) return out;
        const tensor<T> pa = packed(a);
        batch_status status;
        {
            const auto in = pa.request_read();
            auto ww = out.values.request_write();
            auto wv = out.vectors.request_write();
            const T* A = in.data() + pa.offset();
            require_finite_input(where, A, n * n, am.count);
            status = for_each_matrix<B, T>(where, n * n, am.count, [&](auto kernels, std::size_t k) {
                return kernels.eig(n, A + k * n * n, ww.data() + k * n, wv.data() + k * n * n);
            });
            if (status.code == 0) {
                require_finite_complex(where, ww.data(), n, am.count);
                require_finite_complex(where, wv.data(), n * n, am.count);
            }
        }
        if (status.code != 0) log::raise<log::code::linalg_no_convergence>(where, status.matrix);
        return out;
    }

    template<backend::selector B, typename T>
    schur_result<T> schur_impl(const tensor<T>& a, std::string_view where) {
        const matrix_batch am = square_batch_of(a.shape(), where);
        const std::size_t n = am.rows;
        schur_result<T> out{tensor<T>::zeros(a.shape()), tensor<T>::zeros(a.shape())};
        if (n == 0 || am.count == 0) return out;
        const tensor<T> pa = packed(a);
        batch_status status;
        {
            const auto in = pa.request_read();
            auto wt = out.t.request_write();
            auto wz = out.z.request_write();
            const T* A = in.data() + pa.offset();
            require_finite_input(where, A, n * n, am.count);
            status = for_each_matrix<B, T>(where, n * n, am.count, [&](auto kernels, std::size_t k) {
                return kernels.schur(n, A + k * n * n, wt.data() + k * n * n, wz.data() + k * n * n);
            });
            if (status.code == 0) {
                require_finite_result(where, wt.data(), n * n, am.count);
                require_finite_result(where, wz.data(), n * n, am.count);
            }
        }
        if (status.code != 0) log::raise<log::code::linalg_no_convergence>(where, status.matrix);
        return out;
    }
}
