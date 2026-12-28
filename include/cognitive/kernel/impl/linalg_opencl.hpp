#pragma once

/**
 * @file kernel/impl/linalg_opencl.hpp
 * @brief The numeric cores of the linear algebra operations on OpenCL tensors.
 *
 * Only the computation is here. Shape rules, gradients, `lstsq`, `rank` and `cond` are the templates of
 * kernel/impl/ that the CPU tensor uses too. Kernels: kernel/opencl/program/linalg.cl.
 *
 * `schur` and `eig` reduce to Hessenberg form on the device and run the QR iteration (sequential bulge
 * chasing) on the host.
 *
 * `solve`, `inv`, `det`, `lu`, `cholesky` and `qr` launch one kernel per column and wait only to report
 * errors. `svd` (one-sided) and `eigh` (two-sided) are parallel Jacobi iterations and wait once per sweep.
 */

// Empty in builds without OpenCL, so the header still compiles on its own.
#include <cognitive/config.hpp>
#if COGNITIVE_HAS_OPENCL

#include <cognitive/backend/linalg_common.hpp>
#include <cognitive/kernel/native/det_product.hpp>
#include <cognitive/kernel/native/linalg_native_eig.hpp>
#include <cognitive/kernel/impl/eigenvalues.hpp>   // require_finite_complex
#include <cognitive/tensor/tensor_opencl.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace cognitive::detail::cl {
    template<class T>
    using buffer = device::opencl::buffer<T>;

    template<class T>
    device::opencl::task& linalg_kernel(const std::shared_ptr<device::opencl::context>& ctx, const char* name) {
        static_assert(std::is_floating_point_v<T>, "OpenCL linear algebra needs float or double");
        std::string options = std::string("-DT=") + type_name<T>();
        if constexpr (std::is_same_v<T, double>) options += " -DCOGNITIVE_FP64";
        return device::opencl::cached_task(ctx, "linalg.cl", name, options);
    }

    inline cl_ulong u64(std::size_t v) noexcept { return static_cast<cl_ulong>(v); }

    /// `count` zeros on the device.
    inline buffer<cl_int> zero_flags(const std::shared_ptr<device::opencl::context>& ctx, std::size_t count) {
        buffer<cl_int> out(ctx, count);
        out.fill(0, count, 0);
        return out;
    }

    /// The elements in row-major order (waits).
    template<class T>
    std::vector<T> values(const tensor<T, device::kind::opencl>& t) {
        return t.packed().cl_buffer().read();
    }

    /// The first matrix with a non-zero flag, and the flag; {0, 0} when there is none.
    inline batch_status first_flag(const buffer<cl_int>& flags) {
        const std::vector<cl_int> read = flags.read();
        for (std::size_t k = 0; k < read.size(); ++k) {
            if (read[k] != 0) return batch_status{read[k], k};
        }
        return batch_status{};
    }

    enum class matrix_part : cl_uint { unit_lower, upper, lower, halved_lower, identity };

    /// A new `shape` batch holding that part of `in` (same batch, at least as large a matrix).
    template<class T>
    tensor<T, device::kind::opencl> take_part(const tensor<T, device::kind::opencl>& in, const shape_t& shape,
                                              matrix_part part) {
        auto out = tensor<T, device::kind::opencl>::empty_on(in.context(), shape);
        if (out.size() == 0) return out;
        const std::size_t rank = shape.size();
        const std::size_t rows = shape[rank - 2], cols = shape[rank - 1];
        const shape_t& from = in.shape();
        linalg_kernel<T>(in.context(), "take_part").run(
            out.size(), in.cl_buffer(), out.cl_buffer(), u64(rows), u64(cols), u64(from[from.size() - 2]),
            u64(from.back()), static_cast<cl_uint>(part));
        return out;
    }

    /// An LU factorisation in place: `pivot` holds the swapped row of each of the `steps` columns of every
    /// matrix, `info` the 1-based column of its first exactly-zero pivot (0: none).
    struct lu_state {
        buffer<cl_int> pivot, info;
    };

    /// Gaussian elimination with row pivots on the first `steps` columns of the packed `count` x rows x cols
    /// batch `w` (the remaining columns, a right-hand side, are carried along).
    template<class T>
    lu_state lu_factor(tensor<T, device::kind::opencl>& w, std::size_t count, std::size_t rows, std::size_t cols,
                       std::size_t steps) {
        const auto& ctx = w.context();
        lu_state state{buffer<cl_int>(ctx, count * steps), zero_flags(ctx, count)};
        const auto& data = w.cl_buffer();
        for (std::size_t k = 0; k < steps; ++k) {
            linalg_kernel<T>(ctx, "lu_pivot").run(count, data, state.pivot, state.info, u64(rows), u64(cols), u64(k),
                                                  u64(steps));
            linalg_kernel<T>(ctx, "lu_swap").run(count * cols, data, state.pivot, u64(rows), u64(cols), u64(k),
                                                 u64(steps));
            const std::size_t below = rows - k - 1, right = cols - k - 1;
            if (below == 0) continue;
            linalg_kernel<T>(ctx, "lu_factors").run(count * below, data, u64(rows), u64(cols), u64(k));
            if (right > 0) linalg_kernel<T>(ctx, "lu_update").run(count * below * right, data, u64(rows), u64(cols), u64(k));
        }
        return state;
    }

    /// Runs `round(r, rotated)` over sweeps of the tournament of `n` columns until a sweep rotates nothing.
    /// Waits once per sweep. Returns false (and the matrix) when 60 sweeps are not enough.
    template<class Round>
    std::pair<bool, std::size_t> sweeps(const std::shared_ptr<device::opencl::context>& ctx, std::size_t count,
                                        std::size_t n, const Round& round) {
        const std::size_t players = n + n % 2;
        if (players < 2) return {true, 0};
        buffer<cl_int> rotated = zero_flags(ctx, count);
        for (int sweep = 0; sweep < 60; ++sweep) {
            rotated.fill(0, count, 0);
            for (std::size_t r = 0; r + 1 < players; ++r) round(players, r, rotated);
            if (first_flag(rotated).code == 0) return {true, 0};
        }
        return {false, first_flag(rotated).matrix};
    }

    /// The Frobenius norm of every matrix times `factor`, as a packed buffer of `count` values.
    template<class T>
    tensor<T, device::kind::opencl> frobenius(const tensor<T, device::kind::opencl>& w, T factor) {
        return (w.square().sum(-1).sum(-1).sqrt() * factor).reshape({-1}).packed();
    }

    /// One-sided Jacobi: makes the columns of every `m x n` matrix of `w` orthogonal; `v` (identity on entry)
    /// collects the rotations.
    template<class T>
    std::pair<bool, std::size_t> orthogonalize(tensor<T, device::kind::opencl>& w, tensor<T, device::kind::opencl>& v,
                                               std::size_t count, std::size_t m, std::size_t n) {
        const auto& ctx = w.context();
        // A column below this is rounding noise (rank deficiency), as in the CPU kernel.
        const auto norms = frobenius(w, properties::epsilon<T>() * static_cast<T>(std::max(m, n)));
        const auto negligible_sq = (norms * norms).packed();
        return sweeps(ctx, count, n, [&](std::size_t players, std::size_t r, buffer<cl_int>& rotated) {
            linalg_kernel<T>(ctx, "jacobi_round").run(count * (players / 2), w.cl_buffer(), v.cl_buffer(),
                                                      negligible_sq.cl_buffer(), rotated, u64(m), u64(n),
                                                      u64(players), u64(r));
        });
    }

    /// Two-sided Jacobi: makes every symmetric `n x n` matrix of `w` diagonal; `v` (identity on entry)
    /// collects the eigenvectors.
    template<class T>
    std::pair<bool, std::size_t> diagonalize(tensor<T, device::kind::opencl>& w, tensor<T, device::kind::opencl>& v,
                                             std::size_t count, std::size_t n) {
        const auto& ctx = w.context();
        const auto negligible = frobenius(w, properties::epsilon<T>());
        const buffer<T> angles(ctx, count * (n + n % 2));   // (c, s) of every pair
        return sweeps(ctx, count, n, [&](std::size_t players, std::size_t r, buffer<cl_int>& rotated) {
            const std::size_t pairs = players / 2;
            linalg_kernel<T>(ctx, "jacobi_angles").run(count * pairs, w.cl_buffer(), negligible.cl_buffer(), angles,
                                                       rotated, u64(n), u64(players), u64(r));
            const auto apply = [&](const tensor<T, device::kind::opencl>& x, cl_uint side) {
                linalg_kernel<T>(ctx, "jacobi_apply").run(count * pairs * n, x.cl_buffer(), angles, u64(n),
                                                          u64(players), u64(r), side);
            };
            apply(w, 0);
            apply(w, 1);
            apply(v, 0);
        });
    }

    /// `out[:, k] = in[:, order[k]] * scale[k]` for every matrix; `order` and `scale` are count x cols.
    template<class T>
    tensor<T, device::kind::opencl> gather_columns(const tensor<T, device::kind::opencl>& in,
                                                   const std::vector<cl_int>& order, const std::vector<T>& scale) {
        auto out = tensor<T, device::kind::opencl>::empty_on(in.context(), in.shape());
        if (out.size() == 0) return out;
        const std::size_t rows = in.shape()[in.ndim() - 2], cols = in.shape().back();
        const buffer<cl_int> where_from(in.context(), order);
        const buffer<T> by(in.context(), scale);
        linalg_kernel<T>(in.context(), "gather_columns").run(out.size(), in.cl_buffer(), out.cl_buffer(), where_from,
                                                             by, u64(rows), u64(cols));
        return out;
    }
}

namespace cognitive::detail {
    template<typename U, typename T>
    cl_tensor<U> on_device_of(const cl_tensor<T>& like, const tensor<U>& host) {
        const tensor<U> p = packed(host);
        const auto in = p.request_read();
        const U* data = in.data() + p.offset();
        return cl_tensor<U>::from_flat_on(like.context(), p.shape(), std::vector<U>(data, data + p.size()));
    }

    template<typename T>
    cl_tensor<T> identity_of(const cl_tensor<T>& a) { return cl::take_part(a, a.shape(), cl::matrix_part::identity); }

    template<typename T>
    void require_finite_tensor(std::string_view where, const cl_tensor<T>& t, std::size_t count, bool input) {
        if (count == 0 || t.size() == 0) return;
        const autograd::no_grad_guard guard;
        if ((t - t).sum().item() == T{}) return;           // NaN and Inf give NaN here
        const std::vector<T> host = cl::values(t);          // to say which matrix
        if (input) require_finite_input(where, host.data(), host.size() / count, count);
        else require_finite_result(where, host.data(), host.size() / count, count);
    }

    template<typename T>
    cl_tensor<T> squared_column_sums(const cl_tensor<T>& e) {
        return e.detach().square().sum(static_cast<std::ptrdiff_t>(e.ndim()) - 2);
    }

    template<typename T>
    cl_tensor<T> halved_lower(const cl_tensor<T>& p) {
        return cl::take_part(p.packed(), p.shape(), cl::matrix_part::halved_lower);
    }

    /// The rule of `require_symmetric` (16 n eps max|a|), with the maxima taken on the device.
    template<typename T>
    void require_symmetric_matrices(std::string_view where, const cl_tensor<T>& a, std::size_t n) {
        const auto largest = [](const cl_tensor<T>& t) { return cl::values(t.abs().max(-1).max(-1)); };
        const std::vector<T> gap = largest(a - transpose_last(a)), size = largest(a);
        for (std::size_t k = 0; k < gap.size(); ++k) {
            if (static_cast<T>(static_cast<T>(16 * n) * properties::epsilon<T>() * size[k]) < gap[k]) {
                log::raise<log::code::linalg_not_symmetric>(where, k);
            }
        }
    }

    template<backend::selector B, typename T>
    cl_tensor<T> solve_core(const cl_tensor<T>& a, const cl_tensor<T>& b, std::string_view where) {
        const matrix_batch am = matrix_batch_of(a.shape(), where);
        if (am.rows != am.cols) log::raise<log::code::linalg_not_square>(where, shape_text(a.shape()));
        const std::size_t n = am.rows;
        const std::size_t nrhs = solve_columns(a.shape(), b.shape(), am, where);
        if (a.context() != b.context()) log::raise<log::code::device_mismatch>(where);
        if (n == 0 || nrhs == 0 || am.count == 0) return cl_tensor<T>::empty_on(a.context(), b.shape());

        const autograd::no_grad_guard guard;
        require_finite_tensor(where, a, am.count, true);
        require_finite_tensor(where, b, am.count, true);
        const bool vector = b.ndim() == 1 && a.ndim() == 2;
        const std::size_t cols = n + nrhs;
        cl_tensor<T> w = a.packed().cat(vector ? b.unsqueeze(1) : b, -1);        // [a | b]
        const cl::lu_state state = cl::lu_factor(w, am.count, n, cols, n);
        if (const batch_status s = cl::first_flag(state.info); s.code != 0) {
            log::raise<log::code::linalg_singular>(where, s.code, s.matrix);
        }
        const auto& ctx = a.context();
        for (std::size_t k = n; k-- > 0;) {
            cl::linalg_kernel<T>(ctx, "back_divide").run(am.count * nrhs, w.cl_buffer(), cl::u64(n), cl::u64(cols), cl::u64(k));
            if (k > 0) {
                cl::linalg_kernel<T>(ctx, "back_update").run(am.count * k * nrhs, w.cl_buffer(), cl::u64(n), cl::u64(cols),
                                                             cl::u64(k));
            }
        }
        cl_tensor<T> out = w.slice(-1, n, cols).packed();
        require_finite_tensor(where, out, am.count, false);
        return vector ? out.squeeze(1).packed() : out;
    }

    template<backend::selector B, typename T>
    cl_tensor<T> det_core(const cl_tensor<T>& a, const matrix_batch& am, std::string_view where) {
        const std::size_t n = am.rows;
        tensor<T> out = tensor<T>::full(am.batch, T{1});
        if (n > 0 && am.count > 0) {
            const autograd::no_grad_guard guard;
            require_finite_tensor(where, a, am.count, true);
            cl_tensor<T> w = a.packed();
            const cl::lu_state state = cl::lu_factor(w, am.count, n, n, n);
            const std::vector<T> lu = cl::values(w);
            const std::vector<cl_int> pivot = state.pivot.read(), info = state.info.read();
            std::size_t failed = 0;
            int status = 0;
            {
                auto write = out.request_write();
                for (std::size_t k = 0; k < am.count && status == 0; ++k) {
                    if (info[k] != 0) { write.data()[k] = T{}; continue; }
                    backend::scaled_product<T> product;                 // over- and underflow are reported
                    for (std::size_t i = 0; i < n; ++i) {
                        if (pivot[k * n + i] != static_cast<cl_int>(i)) product.multiply(static_cast<T>(-1));
                        product.multiply(lu[k * n * n + i * n + i]);
                    }
                    status = static_cast<int>(product.finish(write.data()[k]));
                    failed = k;
                }
            }
            if (status != 0) raise_det_range(where, failed, status);
        }
        return on_device_of(a, out);
    }

    template<backend::selector B, typename T>
    cl_tensor<T> cholesky_core(const cl_tensor<T>& a, const matrix_batch& am, std::string_view where) {
        const std::size_t n = am.rows;
        if (n == 0 || am.count == 0) return cl_tensor<T>::empty_on(a.context(), a.shape());
        const autograd::no_grad_guard guard;
        require_finite_tensor(where, a, am.count, true);
        require_symmetric_matrices(where, a, n);
        const auto& ctx = a.context();
        cl_tensor<T> w = a.packed();
        cl::buffer<cl_int> info = cl::zero_flags(ctx, am.count);
        for (std::size_t j = 0; j < n; ++j) {
            cl::linalg_kernel<T>(ctx, "cholesky_pivot").run(am.count, w.cl_buffer(), info, cl::u64(n), cl::u64(j));
            const std::size_t below = n - j - 1;
            if (below == 0) continue;
            cl::linalg_kernel<T>(ctx, "cholesky_column").run(am.count * below, w.cl_buffer(), cl::u64(n), cl::u64(j));
            cl::linalg_kernel<T>(ctx, "cholesky_update").run(am.count * below * below, w.cl_buffer(), cl::u64(n), cl::u64(j));
        }
        if (const batch_status s = cl::first_flag(info); s.code != 0) {
            log::raise<log::code::linalg_not_positive_definite>(where, s.matrix);
        }
        cl_tensor<T> out = cl::take_part(w, a.shape(), cl::matrix_part::lower);
        require_finite_tensor(where, out, am.count, false);
        return out;
    }

    template<backend::selector B, typename T>
    qr_result<T, device::kind::opencl> qr_impl(const cl_tensor<T>& a, std::string_view where) {
        const matrix_batch am = matrix_batch_of(a.shape(), where);
        const std::size_t m = am.rows, n = am.cols, k = std::min(m, n);
        const shape_t q_shape = batched(am.batch, {m, k}), r_shape = batched(am.batch, {k, n});
        const auto& ctx = a.context();
        if (k == 0 || am.count == 0) {
            return {cl_tensor<T>::empty_on(ctx, q_shape), cl_tensor<T>::empty_on(ctx, r_shape)};
        }
        const autograd::no_grad_guard guard;
        require_finite_tensor(where, a, am.count, true);
        cl_tensor<T> w = a.packed();
        const cl_tensor<T> reflectors = cl_tensor<T>::empty_on(ctx, batched(am.batch, {k, m}));
        for (std::size_t j = 0; j < k; ++j) {
            cl::linalg_kernel<T>(ctx, "qr_reflector").run(am.count, w.cl_buffer(), reflectors.cl_buffer(), cl::u64(m),
                                                          cl::u64(n), cl::u64(j), cl::u64(k));
            if (j + 1 < n) {
                cl::linalg_kernel<T>(ctx, "qr_apply").run(am.count * (n - j - 1), w.cl_buffer(), reflectors.cl_buffer(),
                                                          cl::u64(m), cl::u64(n), cl::u64(j), cl::u64(k), cl::u64(j + 1));
            }
        }
        cl_tensor<T> q = cl::take_part(a, q_shape, cl::matrix_part::identity);
        for (std::size_t j = k; j-- > 0;) {
            cl::linalg_kernel<T>(ctx, "qr_apply").run(am.count * k, q.cl_buffer(), reflectors.cl_buffer(), cl::u64(m),
                                                      cl::u64(k), cl::u64(j), cl::u64(k), cl::u64(0));
        }
        cl_tensor<T> r = w.slice(-2, 0, k).packed();
        require_finite_tensor(where, q, am.count, false);
        require_finite_tensor(where, r, am.count, false);
        return {q, r};
    }

    template<backend::selector B, typename T>
    lu_result<T, device::kind::opencl> lu_impl(const cl_tensor<T>& a, std::string_view where) {
        const matrix_batch am = matrix_batch_of(a.shape(), where);
        const std::size_t m = am.rows, n = am.cols, k = std::min(m, n);
        const shape_t p_shape = batched(am.batch, {m, m}), l_shape = batched(am.batch, {m, k}),
                      u_shape = batched(am.batch, {k, n});
        const auto& ctx = a.context();
        if (m == 0 || am.count == 0) {
            return {cl_tensor<T>::empty_on(ctx, p_shape), cl_tensor<T>::empty_on(ctx, l_shape),
                    cl_tensor<T>::empty_on(ctx, u_shape)};
        }
        const autograd::no_grad_guard guard;
        require_finite_tensor(where, a, am.count, true);
        std::vector<T> p(am.count * m * m, T{});
        cl_tensor<T> w = a.packed();
        std::vector<cl_int> pivot;
        if (k > 0) pivot = cl::lu_factor(w, am.count, m, n, k).pivot.read();
        std::vector<std::size_t> row(m);                        // row[i]: the row of a now at position i
        for (std::size_t b = 0; b < am.count; ++b) {
            std::iota(row.begin(), row.end(), std::size_t{0});
            for (std::size_t j = 0; j < k; ++j) std::swap(row[j], row[static_cast<std::size_t>(pivot[b * k + j])]);
            for (std::size_t i = 0; i < m; ++i) p[(b * m + row[i]) * m + i] = T{1};
        }
        cl_tensor<T> l = cl::take_part(w, l_shape, cl::matrix_part::unit_lower);
        cl_tensor<T> u = cl::take_part(w, u_shape, cl::matrix_part::upper);
        require_finite_tensor(where, l, am.count, false);
        require_finite_tensor(where, u, am.count, false);
        return {cl_tensor<T>::from_flat_on(ctx, p_shape, p), l, u};
    }

    template<backend::selector B, typename T>
    svd_result<T, device::kind::opencl> svd_impl(const cl_tensor<T>& a, std::string_view where) {
        const matrix_batch am = matrix_batch_of(a.shape(), where);
        const std::size_t m = am.rows, n = am.cols, k = std::min(m, n), count = am.count;
        const shape_t u_shape = batched(am.batch, {m, k}), s_shape = batched(am.batch, {k}),
                      vh_shape = batched(am.batch, {k, n});
        const auto& ctx = a.context();
        if (k == 0 || count == 0) {
            return {cl_tensor<T>::empty_on(ctx, u_shape), cl_tensor<T>::empty_on(ctx, s_shape),
                    cl_tensor<T>::empty_on(ctx, vh_shape)};
        }
        const autograd::no_grad_guard guard;
        require_finite_tensor(where, a, count, true);
        if (m < n) {                                             // the transpose is tall: a^T = u s v^T
            auto t = svd_impl<B>(transpose_last(a).packed(), where);
            return {transpose_last(t.vh).packed(), t.s, transpose_last(t.u).packed()};
        }

        cl_tensor<T> w = a.packed();
        cl_tensor<T> v = cl::take_part(a, batched(am.batch, {n, n}), cl::matrix_part::identity);
        if (const auto [converged, matrix] = cl::orthogonalize(w, v, count, m, n); !converged) {
            log::raise<log::code::svd_no_convergence>(where, matrix);
        }
        const std::vector<T> norms = cl::values(w.square().sum(-2).sqrt());          // count x n
        require_finite_result(where, norms.data(), n, count);

        std::vector<cl_int> order(count * n);
        std::vector<T> s(count * n), inverse(count * n), ones(count * n, T{1});
        std::vector<std::vector<std::size_t>> missing(count);    // columns of u left to complete
        for (std::size_t b = 0; b < count; ++b) {
            const T* length = norms.data() + b * n;
            cl_int* first = order.data() + b * n;
            std::iota(first, first + n, cl_int{0});
            std::stable_sort(first, first + n, [&](cl_int x, cl_int y) { return length[y] < length[x]; });
            const T floor_value = static_cast<T>(properties::epsilon<T>() * static_cast<T>(std::max(m, n)) * length[first[0]]);
            for (std::size_t j = 0; j < n; ++j) {
                const T value = length[first[j]];
                s[b * n + j] = value;
                if (value > floor_value) inverse[b * n + j] = static_cast<T>(T{1} / value);
                else missing[b].push_back(j);
            }
        }
        cl_tensor<T> u = cl::gather_columns(w, order, inverse);
        const cl_tensor<T> vh = transpose_last(cl::gather_columns(v, order, ones)).packed();

        if (std::any_of(missing.begin(), missing.end(), [](const auto& columns) { return !columns.empty(); })) {
            std::vector<T> host = cl::values(u);                 // rare (rank deficient): done on the host
            for (std::size_t b = 0; b < count; ++b) {
                if (missing[b].empty()) continue;
                const auto first = host.begin() + static_cast<std::ptrdiff_t>(b * m * n);
                std::vector<T> one(first, first + static_cast<std::ptrdiff_t>(m * n));
                for (const std::size_t j : missing[b]) backend::native_linalg::complete_column(m, n, one, j, missing[b]);
                std::copy(one.begin(), one.end(), first);
            }
            u = cl_tensor<T>::from_flat_on(ctx, u_shape, host);
        }
        require_finite_tensor(where, u, count, false);
        require_finite_tensor(where, vh, count, false);
        return {u, cl_tensor<T>::from_flat_on(ctx, s_shape, s), vh};
    }

    template<backend::selector B, typename T>
    eigh_result<T, device::kind::opencl> eigh_impl(const cl_tensor<T>& a, std::string_view where) {
        const matrix_batch am = square_batch_of(a.shape(), where);
        const std::size_t n = am.rows, count = am.count;
        const shape_t w_shape = batched(am.batch, {n});
        const auto& ctx = a.context();
        if (n == 0 || count == 0) {
            return {cl_tensor<T>::empty_on(ctx, w_shape), cl_tensor<T>::empty_on(ctx, a.shape())};
        }
        const autograd::no_grad_guard guard;
        require_finite_tensor(where, a, count, true);
        require_symmetric_matrices(where, a, n);

        cl_tensor<T> w = ((a + transpose_last(a)) * static_cast<T>(0.5)).packed();
        cl_tensor<T> v = cl::take_part(a, a.shape(), cl::matrix_part::identity);
        if (const auto [converged, matrix] = cl::diagonalize(w, v, count, n); !converged) {
            log::raise<log::code::linalg_no_convergence>(where, matrix);
        }
        const std::vector<T> diagonal = cl::values(w);
        require_finite_result(where, diagonal.data(), n * n, count);

        std::vector<cl_int> order(count * n);
        std::vector<T> values(count * n), ones(count * n, T{1});
        for (std::size_t b = 0; b < count; ++b) {
            const auto value = [&](cl_int j) { return diagonal[b * n * n + static_cast<std::size_t>(j) * (n + 1)]; };
            cl_int* first = order.data() + b * n;
            std::iota(first, first + n, cl_int{0});
            std::stable_sort(first, first + n, [&](cl_int x, cl_int y) { return value(x) < value(y); });
            for (std::size_t j = 0; j < n; ++j) values[b * n + j] = value(first[j]);
        }
        const cl_tensor<T> vectors = cl::gather_columns(v, order, ones);
        require_finite_tensor(where, vectors, count, false);
        return {cl_tensor<T>::from_flat_on(ctx, w_shape, values), vectors};
    }

    /// The real Schur forms of a batch, on the host: `t` and `z` are count x n x n, matrix k of `t` is
    /// still to be multiplied by `scale[k]`.
    template<typename T>
    struct host_schur {
        std::vector<T> t, z, scale;
    };

    template<typename T>
    host_schur<T> schur_on_host(const cl_tensor<T>& a, const matrix_batch& am, std::string_view where) {
        const std::size_t n = am.rows, count = am.count;
        const auto& ctx = a.context();
        require_finite_tensor(where, a, count, true);

        // Scale every matrix to max |a| = 1, so that squares cannot overflow.
        std::vector<T> scale = cl::values(a.abs().max(-1).max(-1));
        for (T& s : scale) if (s == T{}) s = T{1};
        shape_t per_matrix = am.batch;
        per_matrix.push_back(1);
        per_matrix.push_back(1);
        cl_tensor<T> h = (a / cl_tensor<T>::from_flat_on(ctx, per_matrix, scale)).packed();
        cl_tensor<T> q = cl::take_part(a, a.shape(), cl::matrix_part::identity);

        // Householder reduction to Hessenberg form: h <- Q^T h Q, q <- q Q.
        if (n > 2) {
            const cl::buffer<T> reflectors(ctx, count * n * n);
            for (std::size_t k = 0; k + 2 < n; ++k) {
                const std::size_t j = k + 1;            // the reflector acts on rows / columns j .. n - 1
                cl::linalg_kernel<T>(ctx, "hess_reflector").run(count, h.cl_buffer(), reflectors, cl::u64(n), cl::u64(k));
                cl::linalg_kernel<T>(ctx, "qr_apply").run(count * (n - j), h.cl_buffer(), reflectors, cl::u64(n),
                                                          cl::u64(n), cl::u64(j), cl::u64(n), cl::u64(j));
                for (const cl_tensor<T>* m : {&h, &q}) {
                    cl::linalg_kernel<T>(ctx, "hess_apply_right").run(count * n, m->cl_buffer(), reflectors,
                                                                      cl::u64(n), cl::u64(j));
                }
            }
        }

        host_schur<T> out{cl::values(h), cl::values(q), std::move(scale)};
        std::size_t failed = count;
        for (std::size_t k = 0; k < count && failed == count; ++k) {
            const auto from = static_cast<std::ptrdiff_t>(k * n * n), to = static_cast<std::ptrdiff_t>((k + 1) * n * n);
            std::vector<T> one_h(out.t.begin() + from, out.t.begin() + to);
            std::vector<T> one_q(out.z.begin() + from, out.z.begin() + to);
            if (backend::native_eig::schur_hessenberg(n, one_h, one_q) != 0) failed = k;
            std::copy(one_h.begin(), one_h.end(), out.t.begin() + from);
            std::copy(one_q.begin(), one_q.end(), out.z.begin() + from);
        }
        if (failed != count) log::raise<log::code::linalg_no_convergence>(where, failed);
        return out;
    }

    template<backend::selector B, typename T>
    schur_result<T, device::kind::opencl> schur_impl(const cl_tensor<T>& a, std::string_view where) {
        const matrix_batch am = square_batch_of(a.shape(), where);
        const std::size_t n = am.rows, count = am.count;
        const auto& ctx = a.context();
        if (n == 0 || count == 0) {
            return {cl_tensor<T>::empty_on(ctx, a.shape()), cl_tensor<T>::empty_on(ctx, a.shape())};
        }
        const autograd::no_grad_guard guard;
        host_schur<T> r = schur_on_host(a, am, where);
        for (std::size_t i = 0; i < r.t.size(); ++i) r.t[i] = static_cast<T>(r.t[i] * r.scale[i / (n * n)]);
        require_finite_result(where, r.t.data(), n * n, count);
        require_finite_result(where, r.z.data(), n * n, count);
        return {cl_tensor<T>::from_flat_on(ctx, a.shape(), r.t), cl_tensor<T>::from_flat_on(ctx, a.shape(), r.z)};
    }

    template<backend::selector B, typename T>
    eig_result<T> eig_impl(const cl_tensor<T>& a, std::string_view where) {
        using C = std::complex<T>;
        const matrix_batch am = square_batch_of(a.shape(), where);
        const std::size_t n = am.rows, count = am.count;
        eig_result<T> out{tensor<C>::zeros(batched(am.batch, {n})), tensor<C>::zeros(a.shape())};
        if (n == 0 || count == 0) return out;
        const autograd::no_grad_guard guard;
        const host_schur<T> r = schur_on_host(a, am, where);
        auto ww = out.values.request_write();
        auto wv = out.vectors.request_write();
        for (std::size_t k = 0; k < count; ++k) {
            backend::native_eig::eig_from_schur(n, r.t.data() + k * n * n, r.z.data() + k * n * n, r.scale[k],
                                                ww.data() + k * n, wv.data() + k * n * n);
        }
        require_finite_complex(where, ww.data(), n, count);
        require_finite_complex(where, wv.data(), n * n, count);
        return out;
    }

    /// The sum of the diagonal: element-wise and reductions, which carry the gradient.
    template<typename T>
    cl_tensor<T> trace_impl(const cl_tensor<T>& a, std::string_view where) {
        const matrix_batch am = matrix_batch_of(a.shape(), where);
        auto identity = cl_tensor<T>::empty_on(a.context(), {am.rows, am.cols});
        identity.fill(T{});
        if (std::min(am.rows, am.cols) > 0) {
            auto diagonal = identity.diagonal();
            diagonal.fill(T{1});
        }
        return (a * identity).sum(-1).sum(-1);
    }
}
#endif
