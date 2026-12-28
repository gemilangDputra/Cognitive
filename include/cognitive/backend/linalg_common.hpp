#pragma once

#include <cmath>
#include <concepts>
#include <cstddef>
#include <initializer_list>
#include <string_view>

#include <cognitive/backend/dispatch.hpp>
#include <cognitive/kernel/eigen/eigen_linalg.hpp>
#include <cognitive/kernel/lapack/lapack.hpp>
#include <cognitive/backend/selection.hpp>
#include <cognitive/backend/tags.hpp>
#include <cognitive/log/report.hpp>
#include <cognitive/kernel/native/elementwise.hpp>
#include <cognitive/kernel/native/linalg_batch.hpp>
#include <cognitive/ops/linalg_results.hpp>
#include <cognitive/tensor/paired_read.hpp>
#include <cognitive/kernel/native/linalg_native.hpp>
#include <cognitive/geometry/validate.hpp>
#include <cognitive/tensor/core.hpp>

/**
 * @file linalg_common.hpp
 * @brief What every linear algebra operation shares: the backend choice (`with_linalg`), the batch of matrices
 *        in the last two dimensions, the value-safety checks and a loop over the batch.
 */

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

    template<typename T, device::kind D>
    tensor<T, D> transpose_last(const tensor<T, D>& t) {
        const auto nd = static_cast<std::ptrdiff_t>(t.ndim());
        return t.transpose(nd - 2, nd - 1);
    }
}

namespace cognitive::detail {
    /// The result of a kernel over a batch: the first non-zero code and the matrix that gave it.
    struct batch_status {
        int code = 0;
        std::size_t matrix = 0;
    };

    /// `body(kernels, k)` for each of `count` matrices on the backend `B` picks, until one fails.
    template<backend::selector B, typename T, typename Body>
    batch_status for_each_matrix(std::string_view where, std::size_t elements, std::size_t count, Body&& body) {
        return with_linalg<B, T>(where, elements, [&](auto kernels) {
            for (std::size_t k = 0; k < count; ++k) {
                if (const int code = body(kernels, k)) return batch_status{code, k};
            }
            return batch_status{};
        });
    }

    /// `matrix_batch_of` for operations that need square matrices.
    inline matrix_batch square_batch_of(const shape_t& shape, std::string_view where) {
        matrix_batch m = matrix_batch_of(shape, where);
        if (m.rows != m.cols) log::raise<log::code::linalg_not_square>(where, shape_text(shape));
        return m;
    }

    /// The shape of the batch followed by `tail`.
    inline shape_t batched(const shape_t& batch, std::initializer_list<std::size_t> tail) {
        shape_t shape = batch;
        for (const std::size_t d : tail) shape.push_back(d);
        return shape;
    }

    /// Symmetric up to rounding (`16 n eps max|a|`). The algorithms read one triangle only, so without this
    /// check a non-symmetric matrix would give an answer that looks valid and is not.
    template<typename T>
    void require_symmetric(std::string_view where, const T* data, std::size_t n, std::size_t count) {
        for (std::size_t k = 0; k < count; ++k) {
            const T* a = data + k * n * n;
            T largest{};
            for (std::size_t i = 0; i < n * n; ++i) {
                if (const T v = functor::abs{}(a[i]); largest < v) largest = v;
            }
            const T tolerance = static_cast<T>(static_cast<T>(16 * n) * properties::epsilon<T>() * largest);
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t j = i + 1; j < n; ++j) {
                    const T gap = functor::abs{}(static_cast<T>(a[i * n + j] - a[j * n + i]));
                    if (tolerance < gap) log::raise<log::code::linalg_not_symmetric>(where, k);
                }
            }
        }
    }

    /// A determinant that does not fit its element type (`status` is a `det_status`).
    inline void raise_det_range(std::string_view where, std::size_t matrix, int status) {
        log::raise<log::code::det_out_of_range>(where, matrix,
            status == static_cast<int>(backend::det_status::overflow) ? "overflows" : "underflows");
    }

    /// The columns of `b` in `a x = b` for square `a`: 1 for a vector `b` (2-d `a` only), else its last extent.
    inline std::size_t solve_columns(const shape_t& a, const shape_t& b, const matrix_batch& am, std::string_view where) {
        const auto misfit = [&] { log::raise<log::code::linalg_rhs_shape>(where, shape_text(b), shape_text(a)); };
        if (b.size() == 1 && a.size() == 2) {
            if (b[0] != am.rows) misfit();
            return 1;
        }
        if (b.size() < 2) misfit();
        const matrix_batch bm = matrix_batch_of(b, where);
        if (bm.rows != am.rows || bm.batch != am.batch) misfit();
        return bm.cols;
    }

    // ---- what differs between the devices --------------------------------------------------------
    // The rules, checks and gradients in kernel/impl/ are written once for both devices and call these.
    // The CPU versions are here; the OpenCL ones are declared below and defined in
    // kernel/impl/linalg_opencl.hpp (they have to be declared before the templates that call them).

    /// A host tensor on the device of `like`.
    template<typename U, typename T>
    tensor<U> on_device_of(const tensor<T>&, const tensor<U>& host) { return host; }

    /// The identity matrix in every matrix of the square batch `a`.
    template<typename T>
    tensor<T> identity_of(const tensor<T>& a) {
        tensor<T> out = tensor<T>::zeros(a.shape());
        const std::size_t n = a.shape().back();
        if (out.size() > 0) {
            auto write = out.request_write();
            identity_batch(write.data(), n, out.size() / (n * n));
        }
        return out;
    }

    /// NaN or Inf in `t`, a batch of `count` blocks, is an error: of the input, or of the result.
    template<typename T>
    void require_finite_tensor(std::string_view where, const tensor<T>& t, std::size_t count, bool input) {
        if (count == 0 || t.size() == 0) return;
        const tensor<T> p = packed(t);
        const auto in = p.request_read();
        const T* data = in.data() + p.offset();
        if (input) require_finite_input(where, data, p.size() / count, count);
        else require_finite_result(where, data, p.size() / count, count);
    }

    /// The squared 2-norm of every column of the m x r matrices `e`: batch x r.
    template<typename T>
    tensor<T> squared_column_sums(const tensor<T>& e) {
        const matrix_batch em = matrix_batch_of(e.shape(), "lstsq()");
        shape_t shape = em.batch;
        shape.push_back(em.cols);
        tensor<T> out = tensor<T>::zeros(shape);
        const tensor<T> pe = packed(e);
        const auto in = pe.request_read();
        auto write = out.request_write();
        column_squared_sums(in.data() + pe.offset(), em.rows, em.cols, em.count, write.data());
        return out;
    }

    /// Lower triangle with a halved diagonal of the square matrices `p` (the Cholesky gradient).
    template<typename T>
    tensor<T> halved_lower(const tensor<T>& p) {
        tensor<T> out = p.copy();
        {
            auto write = out.request_write();
            lower_half_diagonal(write.data() + out.offset(), out.size(), out.shape().back());
        }
        return out;
    }

#if COGNITIVE_HAS_OPENCL
    template<typename T> using cl_tensor = tensor<T, device::kind::opencl>;

    template<typename U, typename T> cl_tensor<U> on_device_of(const cl_tensor<T>& like, const tensor<U>& host);
    template<typename T> cl_tensor<T> identity_of(const cl_tensor<T>& a);
    template<typename T> void require_finite_tensor(std::string_view where, const cl_tensor<T>& t, std::size_t count, bool input);
    template<typename T> cl_tensor<T> squared_column_sums(const cl_tensor<T>& e);
    template<typename T> cl_tensor<T> halved_lower(const cl_tensor<T>& p);

    // The numeric cores (no graph). The backend `B` is accepted and ignored, as for `matmul`.
    template<backend::selector B, typename T>
    cl_tensor<T> solve_core(const cl_tensor<T>& a, const cl_tensor<T>& b, std::string_view where);
    template<backend::selector B, typename T>
    cl_tensor<T> det_core(const cl_tensor<T>& a, const matrix_batch& am, std::string_view where);
    template<backend::selector B, typename T>
    cl_tensor<T> cholesky_core(const cl_tensor<T>& a, const matrix_batch& am, std::string_view where);
    template<backend::selector B, typename T>
    qr_result<T, device::kind::opencl> qr_impl(const cl_tensor<T>& a, std::string_view where);
    template<backend::selector B, typename T>
    lu_result<T, device::kind::opencl> lu_impl(const cl_tensor<T>& a, std::string_view where);
    template<backend::selector B, typename T>
    svd_result<T, device::kind::opencl> svd_impl(const cl_tensor<T>& a, std::string_view where);
    template<backend::selector B, typename T>
    eigh_result<T, device::kind::opencl> eigh_impl(const cl_tensor<T>& a, std::string_view where);
    template<backend::selector B, typename T>
    eig_result<T> eig_impl(const cl_tensor<T>& a, std::string_view where);
    template<backend::selector B, typename T>
    schur_result<T, device::kind::opencl> schur_impl(const cl_tensor<T>& a, std::string_view where);
    template<typename T> cl_tensor<T> trace_impl(const cl_tensor<T>& a, std::string_view where);
#endif
}
