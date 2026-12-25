#pragma once

#include <complex>
#include <cstdint>

#include <cognitive/tensor/core.hpp>

/**
 * @file linalg_results.hpp
 * @brief The structs returned by the decompositions that give more than one tensor (`svd_result` is in linalg.hpp).
 */

namespace cognitive {
    template<typename T>
    struct svd_result {
        tensor<T> u, s, vh;
    };
}

namespace cognitive {
    template<typename T> struct qr_result { tensor<T> q, r; };
    template<typename T> struct lu_result { tensor<T> p, l, u; };
    template<typename T> struct eigh_result { tensor<T> values, vectors; };
    template<typename T> struct eig_result { tensor<std::complex<T>> values, vectors; };
    template<typename T> struct schur_result { tensor<T> t, z; };
    template<typename T> struct lstsq_result {
        tensor<T> solution, residuals;
        tensor<std::int64_t> rank;
        tensor<T> singular_values;
    };
}
