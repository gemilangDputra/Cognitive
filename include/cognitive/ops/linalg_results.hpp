#pragma once

#include <complex>
#include <cstdint>

#include <cognitive/tensor/core.hpp>

/**
 * @file linalg_results.hpp
 * @brief The structs returned by the decompositions that give more than one tensor on the device of their input.
 */

namespace cognitive {
    // The default device (cpu) is given by the forward declarations in tensor/definition.hpp.
    template<typename T, device::kind D> struct svd_result { tensor<T, D> u, s, vh; };
    template<typename T, device::kind D> struct qr_result { tensor<T, D> q, r; };
    template<typename T, device::kind D> struct lu_result { tensor<T, D> p, l, u; };
    template<typename T, device::kind D> struct eigh_result { tensor<T, D> values, vectors; };
    template<typename T> struct eig_result { tensor<std::complex<T>> values, vectors; };
    template<typename T, device::kind D> struct schur_result { tensor<T, D> t, z; };
    template<typename T, device::kind D> struct lstsq_result {
        tensor<T, D> solution, residuals;
        tensor<std::int64_t, D> rank;
        tensor<T, D> singular_values;
    };
}
