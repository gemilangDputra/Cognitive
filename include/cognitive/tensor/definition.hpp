#pragma once

#include <cstddef>
#include <vector>

#include <cognitive/device/kind.hpp>

/**
 * @file definition.hpp
 * @brief Vocabulary type and forward declarations shared by every module.
 */

namespace cognitive {
    /// Extent (or stride) of every dimension, outermost dimension first.
    using shape_t = std::vector<std::size_t>;

    /// The device is part of the type: it is chosen at compile time and never changes.
    /// `tensor<T>` is on the CPU; `tensor<T, device::kind::opencl>` is in OpenCL device memory.
    template<typename T, device::kind D = device::kind::cpu>
    class tensor;

    /// The results of the decompositions (ops/linalg_results.hpp), on the device of their input.
    template<typename T, device::kind D = device::kind::cpu> struct svd_result;
    template<typename T, device::kind D = device::kind::cpu> struct qr_result;
    template<typename T, device::kind D = device::kind::cpu> struct lu_result;
    template<typename T, device::kind D = device::kind::cpu> struct eigh_result;
    template<typename T> struct eig_result;       // always on the host (std::complex)
    template<typename T, device::kind D = device::kind::cpu> struct schur_result;
    template<typename T, device::kind D = device::kind::cpu> struct lstsq_result;

    namespace autograd {
        template<typename T, device::kind D = device::kind::cpu>
        class node;
    }
}
