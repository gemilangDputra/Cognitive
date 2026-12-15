#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <string_view>
#include <vector>

#include <cognitive/autograd/record.hpp>
#include <cognitive/backend/det_product.hpp>
#include <cognitive/backend/dispatch.hpp>
#include <cognitive/backend/eigen_linalg.hpp>
#include <cognitive/backend/lapack.hpp>
#include <cognitive/backend/selection.hpp>
#include <cognitive/backend/tags.hpp>
#include <cognitive/ops/elementwise.hpp>
#include <cognitive/ops/linalg_native.hpp>
#include <cognitive/ops/matmul.hpp>
#include <cognitive/ops/paired_read.hpp>
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/shape/validate.hpp>
#include <cognitive/tensor/core.hpp>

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
 *   native      LU with partial pivoting, one-sided Jacobi SVD (ops/linalg_native.hpp)
 *   lapack      getrf / getrs / gesdd (backend/lapack.hpp), or an error if not compiled in
 *   eigen       PartialPivLU / BDCSVD (backend/eigen_linalg.hpp), or an error if not compiled in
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
 * Value safety, the same for every backend: NaN or Inf in an input is an error (`linalg_non_finite`); a finite
 * input that gives a NaN or Inf result is an error (`linalg_result_not_finite`); a determinant that overflows
 * the element type, or that underflows to zero or a subnormal while no pivot is zero, is an error
 * (`det_out_of_range`). A determinant that is exactly 0 because a pivot is exactly 0 is a valid answer.
 */

namespace cognitive {
    template<typename T>
    struct svd_result {
        tensor<T> u, s, vh;
    };
}

namespace cognitive::detail {
    /// Runs `op(kernels)` on the linalg backend `B` picks for matrices of `elements` entries.
    template<backend::selector B, typename T, typename Op>
    auto with_linalg(std::string_view where, std::size_t elements, Op&& op) -> decltype(op(backend::native_linalg{})) {
        if constexpr (std::same_as<B, backend::blas> || std::same_as<B, backend::onednn>) {
            if constexpr (!backend::compiled_in<B>) {
                backend::detail_dispatch::not_compiled<B>(where);
            } else {
                backend::detail_dispatch::unsupported<B>(where, where,
                    "it has no linear algebra routines (use backend::lapack or backend::eigen)");
            }
        } else if constexpr (std::same_as<B, backend::native>) {
            backend::note(backend::kind::native);
            return op(backend::native_linalg{});
        } else {   // lapack, eigen or automatic
            constexpr bool explicit_lapack = std::same_as<B, backend::lapack>;
            constexpr bool explicit_eigen = std::same_as<B, backend::eigen>;
            constexpr bool automatic = std::same_as<B, backend::automatic>;
            [[maybe_unused]] const bool big = elements >= backend::linalg_min_elements;
#if COGNITIVE_HAS_LAPACK
            if constexpr ((explicit_lapack || automatic) && backend::lapack_scalar<T>) {
                if (explicit_lapack || (big && backend::lapack_enabled())) {
                    backend::note(backend::kind::lapack);
                    return op(backend::lapack_linalg{});
                }
            }
#endif
            if constexpr (explicit_lapack) {
                if constexpr (!config::has_lapack) backend::detail_dispatch::not_compiled<B>(where);
                else backend::detail_dispatch::unsupported<B>(where, where, "the element type is not float or double");
            }
#if COGNITIVE_HAS_EIGEN
            if constexpr ((explicit_eigen || automatic) && backend::eigen_scalar<T>) {
                if (explicit_eigen || (big && backend::eigen_enabled())) {
                    backend::note(backend::kind::eigen);
                    return op(backend::eigen_linalg{});
                }
            }
#endif
            if constexpr (explicit_eigen) {
                if constexpr (!config::has_eigen) backend::detail_dispatch::not_compiled<B>(where);
                else backend::detail_dispatch::unsupported<B>(where, where, "the element type is not float or double");
            }
            backend::note(backend::kind::native);
            return op(backend::native_linalg{});
        }
    }

    /// The last two dimensions as a matrix, and the leading ones as a batch.
    struct matrix_batch {
        std::size_t rows, cols, count;
        shape_t batch;
    };
    inline matrix_batch matrix_batch_of(const shape_t& shape, std::string_view where) {
        if (shape.size() < 2) log::raise<log::code::linalg_ndim>(where, shape_text(shape));
        matrix_batch m{shape[shape.size() - 2], shape.back(), 1, shape_t(shape.begin(), shape.end() - 2)};
        m.count = numel_unchecked(m.batch);
        return m;
    }

    /// The index of the first of `count` matrices (`per` entries each) that holds NaN or Inf, or `count` if none does.
    /// An element type that cannot hold them (a fixed-point type, say) always passes.
    template<typename T>
    std::size_t first_non_finite(const T* data, std::size_t per, std::size_t count) {
        if constexpr (std::floating_point<T>) {
            for (std::size_t k = 0; k < count; ++k) {
                for (std::size_t i = 0; i < per; ++i) {
                    if (!std::isfinite(data[k * per + i])) return k;
                }
            }
        }
        return count;
    }

    /// Every backend gets the same rule: NaN or Inf in an input is an error, never a number that looks valid.
    template<typename T>
    void require_finite_input(std::string_view where, const T* data, std::size_t per, std::size_t count) {
        if (const std::size_t k = first_non_finite(data, per, count); k != count) {
            log::raise<log::code::linalg_non_finite>(where, k);
        }
    }

    /// A finite input must not give a NaN or Inf result (overflow, or a problem too badly conditioned).
    template<typename T>
    void require_finite_result(std::string_view where, const T* data, std::size_t per, std::size_t count) {
        if (const std::size_t k = first_non_finite(data, per, count); k != count) {
            log::raise<log::code::linalg_result_not_finite>(where, k);
        }
    }

    template<typename T>
    tensor<T> transpose_last(const tensor<T>& t) {
        const auto nd = static_cast<std::ptrdiff_t>(t.ndim());
        return t.transpose(nd - 2, nd - 1);
    }

    /// `x` with `a x = b` (no graph). `b` is `n x k` with the batch of `a`, or a vector for a 2-d `a`.
    template<backend::selector B, typename T>
    tensor<T> solve_core(const tensor<T>& a, const tensor<T>& b, std::string_view where) {
        const matrix_batch am = matrix_batch_of(a.shape(), where);
        if (am.rows != am.cols) log::raise<log::code::linalg_not_square>(where, shape_text(a.shape()));
        const std::size_t n = am.rows;
        std::size_t nrhs = 1;
        if (b.ndim() == 1 && a.ndim() == 2) {
            if (b.shape()[0] != n) log::raise<log::code::linalg_rhs_shape>(where, shape_text(b.shape()), shape_text(a.shape()));
        } else {
            if (b.ndim() < 2) log::raise<log::code::linalg_rhs_shape>(where, shape_text(b.shape()), shape_text(a.shape()));
            const matrix_batch bm = matrix_batch_of(b.shape(), where);
            if (bm.rows != n || bm.batch != am.batch) {
                log::raise<log::code::linalg_rhs_shape>(where, shape_text(b.shape()), shape_text(a.shape()));
            }
            nrhs = bm.cols;
        }
        tensor<T> out = tensor<T>::empty(b.shape());
        if (n == 0 || nrhs == 0 || am.count == 0) return out;

        const tensor<T> pa = packed(a), pb = packed(b);
        std::size_t failed = 0;
        int info = 0;
        {
            const paired_read<T> in(pa, pb);
            auto write = out.request_write();
            const T* A = in.a() + pa.offset();
            const T* R = in.b() + pb.offset();
            T* X = write.data();
            require_finite_input(where, A, n * n, am.count);
            require_finite_input(where, R, n * nrhs, am.count);
            info = with_linalg<B, T>(where, n * n, [&](auto kernels) {
                for (std::size_t k = 0; k < am.count; ++k) {
                    if (const int code = kernels.solve(n, nrhs, A + k * n * n, R + k * n * nrhs, X + k * n * nrhs)) {
                        failed = k;
                        return code;
                    }
                }
                return 0;
            });
            if (info == 0) require_finite_result(where, X, n * nrhs, am.count);
        }
        if (info != 0) log::raise<log::code::linalg_singular>(where, info, failed);
        return out;
    }

    template<backend::selector B, typename T>
    tensor<T> solve_impl(const tensor<T>& a, const tensor<T>& b, std::string_view where) {
        tensor<T> out = solve_core<B>(a, b, where);
        if constexpr (autograd::differentiable<T>) {
            if (autograd::needs_graph(a, b)) {
                autograd::record(out, "Solve", std::array{&a, &b}, {&a, a.requires_grad() ? &out : nullptr},
                    [a, b, x = out.detach(), na = a.requires_grad(), nb = b.requires_grad()](const tensor<T>& g) {
                        // a x = b:  gb = a^-T g,  ga = -gb x^T
                        autograd::grad_list<T> r(2);
                        const tensor<T> gb = solve_core<backend::automatic>(transpose_last(a.detach()), g, "backward()");
                        if (nb) r[1] = gb;
                        if (na) {
                            if (b.ndim() == 1 && a.ndim() == 2) r[0] = -(gb.unsqueeze(1).matmul(x.unsqueeze(0)));
                            else r[0] = -(gb.matmul(transpose_last(x)));
                        }
                        return r;
                    });
            }
        }
        return out;
    }

    template<backend::selector B, typename T>
    tensor<T> inv_core(const tensor<T>& a, std::string_view where) {
        const matrix_batch am = matrix_batch_of(a.shape(), where);
        if (am.rows != am.cols) log::raise<log::code::linalg_not_square>(where, shape_text(a.shape()));
        tensor<T> identity = tensor<T>::zeros(a.shape());
        {
            auto write = identity.request_write();
            const std::size_t n = am.rows;
            for (std::size_t k = 0; k < am.count; ++k) {
                for (std::size_t i = 0; i < n; ++i) write.data()[k * n * n + i * n + i] = T{1};
            }
        }
        return solve_core<B>(a, identity, where);
    }

    template<backend::selector B, typename T>
    tensor<T> inv_impl(const tensor<T>& a, std::string_view where) {
        tensor<T> out = inv_core<B>(a, where);
        if constexpr (autograd::differentiable<T>) {
            if (autograd::needs_graph(a)) {
                autograd::record(out, "Inv", std::array{&a}, {&out}, [y = out.detach()](const tensor<T>& g) {
                    // y = a^-1:  ga = -y^T g y^T
                    const tensor<T> yt = transpose_last(y);
                    autograd::grad_list<T> r;
                    r.emplace_back(-(yt.matmul(g).matmul(yt)));
                    return r;
                });
            }
        }
        return out;
    }

    template<backend::selector B, typename T>
    tensor<T> det_impl(const tensor<T>& a, std::string_view where) {
        const matrix_batch am = matrix_batch_of(a.shape(), where);
        if (am.rows != am.cols) log::raise<log::code::linalg_not_square>(where, shape_text(a.shape()));
        const std::size_t n = am.rows;
        tensor<T> out = tensor<T>::full(am.batch, T{1});
        std::size_t failed = 0;
        int status = 0;
        if (n > 0 && am.count > 0) {
            const tensor<T> pa = packed(a);
            const auto in = pa.request_read();
            auto write = out.request_write();
            const T* A = in.data() + pa.offset();
            T* D = write.data();
            require_finite_input(where, A, n * n, am.count);
            status = with_linalg<B, T>(where, n * n, [&](auto kernels) {
                for (std::size_t k = 0; k < am.count; ++k) {
                    if (const int code = kernels.det(n, A + k * n * n, D[k])) {   // overflow / underflow
                        failed = k;
                        return code;
                    }
                }
                return 0;
            });
        }
        if (status != 0) {
            log::raise<log::code::det_out_of_range>(where, failed,
                                                   status == static_cast<int>(backend::det_status::overflow) ? "overflows" : "underflows");
        }
        if constexpr (autograd::differentiable<T>) {
            if (autograd::needs_graph(a)) {
                autograd::record(out, "Det", std::array{&a}, {&a, &out}, [a, d = out.detach(), batch = am.batch](const tensor<T>& g) {
                    // d(det a) = det(a) a^-T
                    std::vector<std::ptrdiff_t> column(batch.begin(), batch.end());
                    column.push_back(1);
                    column.push_back(1);
                    const tensor<T> scale = (g * d).reshape(column);
                    autograd::grad_list<T> r;
                    r.emplace_back(scale * transpose_last(inv_core<backend::automatic>(a.detach(), "backward()")));
                    return r;
                });
            }
        }
        return out;
    }

    template<backend::selector B, typename T>
    svd_result<T> svd_impl(const tensor<T>& a, std::string_view where) {
        const matrix_batch am = matrix_batch_of(a.shape(), where);
        const std::size_t m = am.rows, n = am.cols, k = std::min(m, n);
        shape_t u_shape = am.batch, s_shape = am.batch, vh_shape = am.batch;
        u_shape.push_back(m);   u_shape.push_back(k);
        s_shape.push_back(k);
        vh_shape.push_back(k);  vh_shape.push_back(n);
        svd_result<T> out{tensor<T>::zeros(u_shape), tensor<T>::zeros(s_shape), tensor<T>::zeros(vh_shape)};
        if (k == 0 || am.count == 0) return out;

        const tensor<T> pa = packed(a);
        std::size_t failed = 0;
        int info = 0;
        {
            const auto in = pa.request_read();
            auto wu = out.u.request_write();
            auto ws = out.s.request_write();
            auto wv = out.vh.request_write();
            const T* A = in.data() + pa.offset();
            require_finite_input(where, A, m * n, am.count);
            info = with_linalg<B, T>(where, m * n, [&](auto kernels) {
                for (std::size_t b = 0; b < am.count; ++b) {
                    if (const int code = kernels.svd(m, n, A + b * m * n, wu.data() + b * m * k, ws.data() + b * k,
                                                     wv.data() + b * k * n)) {
                        failed = b;
                        return code;
                    }
                }
                return 0;
            });
            if (info == 0) {
                require_finite_result(where, wu.data(), m * k, am.count);
                require_finite_result(where, ws.data(), k, am.count);
                require_finite_result(where, wv.data(), k * n, am.count);
            }
        }
        if (info != 0) log::raise<log::code::svd_no_convergence>(where, failed);
        return out;
    }
}

namespace cognitive {
    template<backend::selector B = backend::automatic, typename T> requires properties::can_float_math<T>
    tensor<T> solve(const tensor<T>& a, const tensor<T>& b) { return detail::solve_impl<B>(a, b, "solve()"); }

    template<backend::selector B = backend::automatic, typename T> requires properties::can_float_math<T>
    tensor<T> inv(const tensor<T>& a) { return detail::inv_impl<B>(a, "inv()"); }

    template<backend::selector B = backend::automatic, typename T> requires properties::can_float_math<T>
    tensor<T> det(const tensor<T>& a) { return detail::det_impl<B>(a, "det()"); }

    template<backend::selector B = backend::automatic, typename T> requires properties::can_float_math<T>
    svd_result<T> svd(const tensor<T>& a) { return detail::svd_impl<B>(a, "svd()"); }

    template<typename T> tensor<T> tensor<T>::solve(const tensor& b) const requires properties::can_float_math<T> { return cognitive::solve(*this, b); }
    template<typename T> tensor<T> tensor<T>::inv() const requires properties::can_float_math<T> { return cognitive::inv(*this); }
    template<typename T> tensor<T> tensor<T>::det() const requires properties::can_float_math<T> { return cognitive::det(*this); }
    template<typename T> svd_result<T> tensor<T>::svd() const requires properties::can_float_math<T> { return cognitive::svd(*this); }
}
