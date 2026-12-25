#pragma once

#include <cstddef>
#include <vector>

/**
 * @file definition.hpp
 * @brief Vocabulary type and forward declarations shared by every module.
 */

namespace cognitive {
    /// Extent (or stride) of every dimension, outermost dimension first.
    using shape_t = std::vector<std::size_t>;

    template<typename T>
    class tensor;

    /// The result of `svd`: `a = u * diag(s) * vh` (ops/linalg.hpp).
    template<typename T>
    struct svd_result;
    template<typename T> struct qr_result;
    template<typename T> struct lu_result;
    template<typename T> struct eigh_result;
    template<typename T> struct eig_result;
    template<typename T> struct schur_result;
    template<typename T> struct lstsq_result;

    namespace autograd {
        template<typename T>
        class node;
    }
}
