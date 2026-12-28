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

/**
 * @file factorizations.hpp
 * @brief Implementation behind cognitive/ops/factorizations.hpp: validation, kernel calls, autograd.
 */

namespace cognitive::detail {
    /// `l` with `a = l l^T` on the CPU (no graph).
    template<backend::selector B, typename T>
    tensor<T> cholesky_core(const tensor<T>& a, const matrix_batch& am, std::string_view where) {
        const std::size_t n = am.rows;
        tensor<T> out = tensor<T>::zeros(a.shape());
        if (n > 0 && am.count > 0) {
            const tensor<T> pa = packed(a);
            batch_status status;
            {
                const auto in = pa.request_read();
                auto write = out.request_write();
                const T* A = in.data() + pa.offset();
                T* L = write.data();
                require_finite_input(where, A, n * n, am.count);
                require_symmetric(where, A, n, am.count);
                status = for_each_matrix<B, T>(where, n * n, am.count, [&](auto kernels, std::size_t k) {
                    return kernels.cholesky(n, A + k * n * n, L + k * n * n);
                });
                if (status.code == 0) require_finite_result(where, L, n * n, am.count);
            }
            if (status.code != 0) log::raise<log::code::linalg_not_positive_definite>(where, status.matrix);
        }
        return out;
    }

    template<backend::selector B, typename T, device::kind D>
    tensor<T, D> cholesky_impl(const tensor<T, D>& a, std::string_view where) {
        const matrix_batch am = square_batch_of(a.shape(), where);
        tensor<T, D> out = cholesky_core<B>(a, am, where);
        if constexpr (autograd::differentiable<T>) {
            if (autograd::needs_graph(a)) {
                autograd::record(out, "Cholesky", std::array{&a}, {&out}, [l = out.detach()](const tensor<T, D>& g) {
                    // P = lower(l^T g) with a halved diagonal;  ga = sym(l^-T P l^-1)
                    const tensor<T, D> lt = transpose_last(l);
                    const tensor<T, D> p = halved_lower(lt.matmul(g));
                    const tensor<T, D> x = solve_core<backend::automatic>(lt, p, "backward()");        // l^-T P
                    const tensor<T, D> y = solve_core<backend::automatic>(lt, transpose_last(x), "backward()");
                    autograd::grad_list<T, D> r;
                    r.emplace_back((y + transpose_last(y)) * (T{1} / (T{1} + T{1})));
                    return r;
                });
            }
        }
        return out;
    }

    template<backend::selector B, typename T>
    qr_result<T> qr_impl(const tensor<T>& a, std::string_view where) {
        const matrix_batch am = matrix_batch_of(a.shape(), where);
        const std::size_t m = am.rows, n = am.cols, k = std::min(m, n);
        qr_result<T> out{tensor<T>::zeros(batched(am.batch, {m, k})), tensor<T>::zeros(batched(am.batch, {k, n}))};
        if (k == 0 || am.count == 0) return out;
        const tensor<T> pa = packed(a);
        batch_status status;
        {
            const auto in = pa.request_read();
            auto wq = out.q.request_write();
            auto wr = out.r.request_write();
            const T* A = in.data() + pa.offset();
            require_finite_input(where, A, m * n, am.count);
            status = for_each_matrix<B, T>(where, m * n, am.count, [&](auto kernels, std::size_t i) {
                return kernels.qr(m, n, A + i * m * n, wq.data() + i * m * k, wr.data() + i * k * n);
            });
            if (status.code == 0) {
                require_finite_result(where, wq.data(), m * k, am.count);
                require_finite_result(where, wr.data(), k * n, am.count);
            }
        }
        if (status.code != 0) log::raise<log::code::linalg_no_convergence>(where, status.matrix);
        return out;
    }

    template<backend::selector B, typename T>
    lu_result<T> lu_impl(const tensor<T>& a, std::string_view where) {
        const matrix_batch am = matrix_batch_of(a.shape(), where);
        const std::size_t m = am.rows, n = am.cols, k = std::min(m, n);
        lu_result<T> out{tensor<T>::zeros(batched(am.batch, {m, m})), tensor<T>::zeros(batched(am.batch, {m, k})),
                         tensor<T>::zeros(batched(am.batch, {k, n}))};
        if (m == 0 || am.count == 0) return out;
        const tensor<T> pa = packed(a);
        batch_status status;
        {
            const auto in = pa.request_read();
            auto wp = out.p.request_write();
            auto wl = out.l.request_write();
            auto wu = out.u.request_write();
            const T* A = in.data() + pa.offset();
            require_finite_input(where, A, m * n, am.count);
            status = for_each_matrix<B, T>(where, m * n, am.count, [&](auto kernels, std::size_t i) {
                return kernels.lu(m, n, A + i * m * n, wp.data() + i * m * m, wl.data() + i * m * k,
                                  wu.data() + i * k * n);
            });
            if (status.code == 0) {
                require_finite_result(where, wl.data(), m * k, am.count);
                require_finite_result(where, wu.data(), k * n, am.count);
            }
        }
        if (status.code != 0) log::raise<log::code::linalg_no_convergence>(where, status.matrix);
        return out;
    }
}
