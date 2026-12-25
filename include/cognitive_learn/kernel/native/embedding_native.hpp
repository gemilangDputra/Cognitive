#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <vector>
#include <cognitive/log/report.hpp>
#include <cognitive_learn/module.hpp>

/**
 * @file embedding_native.hpp
 * @brief Id checking, row gather and gradient scatter of `embedding`.
 */

namespace cognitive::learn::functional::detail {
    /// The row an id value names, checked against `rows`.
    template<class I>
    std::size_t embedding_row(const I& v, std::size_t rows) {
        if constexpr (std::is_floating_point_v<I>) {
            if (!std::isfinite(v) || std::floor(v) != v) {
                log::raise<log::code::embedding_value>("embedding()", static_cast<double>(v));
            }
            if (v < I{0} || v >= static_cast<I>(rows)) {
                log::raise<log::code::embedding_index>("embedding()", static_cast<double>(v), rows);
            }
            return static_cast<std::size_t>(v);
        } else if constexpr (std::is_integral_v<I>) {
            if (v < I{0} || static_cast<std::uintmax_t>(v) >= static_cast<std::uintmax_t>(rows)) {
                log::raise<log::code::embedding_index>("embedding()", static_cast<long long>(v), rows);
            }
            return static_cast<std::size_t>(v);
        } else {
            // Any other number-like id type (fixed-point, a wrapper around an integer, ...): judged
            // by its value, through `long double`.
            const long double x = static_cast<long double>(v);
            if (!std::isfinite(x) || std::floor(x) != x) {
                log::raise<log::code::embedding_value>("embedding()", static_cast<double>(x));
            }
            if (x < 0.0L || x >= static_cast<long double>(rows)) {
                log::raise<log::code::embedding_index>("embedding()", static_cast<double>(x), rows);
            }
            return static_cast<std::size_t>(x);
        }
    }

    /// `out[i]` = row `picked[i]` of the {rows, dim} table `w`.
    template<class T>
    void embedding_gather(const std::vector<std::size_t>& picked, std::size_t dim, const T* w, T* out) {
        for (std::size_t i = 0; i < picked.size(); ++i) {
            const T* row = w + picked[i] * dim;
            for (std::size_t k = 0; k < dim; ++k) out[i * dim + k] = row[k];
        }
    }

    /// Adds gradient row i into row `picked[i]` of `dst`; the padding row receives none.
    template<class T>
    void embedding_scatter(const std::vector<std::size_t>& picked, std::size_t dim,
                           const std::optional<std::size_t>& padding_idx, const T* src, T* dst) {
        for (std::size_t i = 0; i < picked.size(); ++i) {
            if (padding_idx && picked[i] == *padding_idx) continue;
            for (std::size_t k = 0; k < dim; ++k) dst[picked[i] * dim + k] += src[i * dim + k];
        }
    }
}
