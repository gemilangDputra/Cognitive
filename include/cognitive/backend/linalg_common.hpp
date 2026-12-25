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

    template<typename T>
    tensor<T> transpose_last(const tensor<T>& t) {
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
}
