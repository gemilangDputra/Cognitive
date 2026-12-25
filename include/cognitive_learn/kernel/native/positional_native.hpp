#pragma once

#include <cmath>
#include <cstddef>
#include <vector>
#include <cognitive_learn/module.hpp>

/**
 * @file positional_native.hpp
 * @brief Sinusoidal table and pair rotation.
 */

namespace cognitive::learn::functional::detail {
    template<class T>
    void sinusoid_fill(T* table, std::size_t length, std::size_t dim, std::size_t offset) {
        for (std::size_t pos = 0; pos < length; ++pos) {
            for (std::size_t i = 0; i < dim; ++i) {
                const double freq = std::pow(10000.0, -static_cast<double>(i - i % 2) / static_cast<double>(dim));
                const double angle = static_cast<double>(pos + offset) * freq;
                table[pos * dim + i] = static_cast<T>(i % 2 == 0 ? std::sin(angle) : std::cos(angle));
            }
        }
    }

    /// Rotates every pair of the packed {..., length, dim} array `src` into `dst`.
    template<class T>
    void rotate_pairs_kernel(const T* src, T* dst, std::size_t size, std::size_t dim, std::size_t length,
                             std::size_t offset, double base, double sign) {
        std::vector<T> cs(length * dim / 2), sn(length * dim / 2);
        for (std::size_t pos = 0; pos < length; ++pos) {
            for (std::size_t i = 0; i < dim / 2; ++i) {
                const double angle = sign * static_cast<double>(pos + offset) *
                                     std::pow(base, -2.0 * static_cast<double>(i) / static_cast<double>(dim));
                cs[pos * dim / 2 + i] = static_cast<T>(std::cos(angle));
                sn[pos * dim / 2 + i] = static_cast<T>(std::sin(angle));
            }
        }
        for (std::size_t n = 0; n < size; n += 2) {
            const std::size_t pos = (n / dim) % length;
            const std::size_t t = pos * (dim / 2) + (n % dim) / 2;
            const T a = src[n], b = src[n + 1];
            dst[n] = a * cs[t] - b * sn[t];
            dst[n + 1] = a * sn[t] + b * cs[t];
        }
    }
}
