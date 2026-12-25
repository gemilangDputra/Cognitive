#pragma once

#include <algorithm>
#include <type_traits>

#include <cognitive/geometry/iterate.hpp>
#include <cognitive/kernel/native/parallel.hpp>
#include <cognitive/kernel/native/checked.hpp>
#include <cognitive/geometry/matmul_plan.hpp>
#include <cognitive/properties/is_number_like.hpp>

/**
 * @file matmul_native.hpp
 * @brief The built-in matrix product kernel: always available, any element type.
 *
 *  - Number-like types (`properties::number_like`): `i-k-j` loop order (the inner loop walks a row of B
 *    and a row of C contiguously, which vectorises), rows split across
 *    threads once the work is large enough.
 *    Integer elements go through kernel/native/checked.hpp, like `+` and `*`: signed overflow throws.
 *  - Other types: a plain dot product per element that starts from the first
 *    product, so `T` needs no zero.
 *
 * The pointers are the first element of each operand.
 */

namespace cognitive::detail {
    /// Work (multiply-adds) below which one thread is faster than several.
    inline constexpr std::size_t native_parallel_work = std::size_t{1} << 18;

    template<typename T>
    void matmul_matrix_native(const matmul_plan& p, const T* a, const T* b, T* c) {
        const std::size_t N = p.N, K = p.K;

        if constexpr (properties::number_like<T>) {
            const auto rows = [&](std::size_t first, std::size_t last) {
                for (std::size_t i = first; i < last; ++i) {
                    T* row = c + i * N;
                    std::fill_n(row, N, T{});
                    for (std::size_t k = 0; k < K; ++k) {
                        const T aik = a[i * p.a_row + k * p.a_col];
                        const T* brow = b + k * p.b_row;
                        if constexpr (checked::is_integer<T>) {
                            for (std::size_t j = 0; j < N; ++j) {
                                row[j] = checked::add<T>(row[j], checked::mul<T>(aik, brow[j * p.b_col], "matmul()"), "matmul()");
                            }
                        } else if (p.b_col == 1) {
                            for (std::size_t j = 0; j < N; ++j) row[j] = static_cast<T>(row[j] + aik * brow[j]);
                        } else {
                            for (std::size_t j = 0; j < N; ++j) row[j] = static_cast<T>(row[j] + aik * brow[j * p.b_col]);
                        }
                    }
                }
            };
            const std::size_t per_row = std::max<std::size_t>(N * K, 1);
            parallel_for(p.M, std::max<std::size_t>(native_parallel_work / per_row, 1), rows);
        } else {
            for (std::size_t i = 0; i < p.M; ++i) {
                for (std::size_t j = 0; j < N; ++j) {
                    T sum{};
                    if (K > 0) {
                        sum = a[i * p.a_row] * b[j * p.b_col];
                        for (std::size_t k = 1; k < K; ++k) {
                            sum = sum + a[i * p.a_row + k * p.a_col] * b[k * p.b_row + j * p.b_col];
                        }
                    }
                    c[i * N + j] = sum;
                }
            }
        }
    }

    /// All batches with the native kernel.
    template<typename T>
    void matmul_native(const matmul_plan& p, const T* a, const T* b, T* out) {
        for_each_offset(p.batch,
                        [&](std::size_t ba, std::size_t bb, std::size_t bo) { matmul_matrix_native(p, a + ba, b + bb, out + bo); },
                        operand{&p.a_batch_stride, 0}, operand{&p.b_batch_stride, 0}, operand{&p.out_batch_stride, 0});
    }
}
