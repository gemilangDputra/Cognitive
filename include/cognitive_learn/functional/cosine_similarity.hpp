#pragma once

/**
 * @file functional/cosine_similarity.hpp
 * @brief Cosine similarity along one dimension: sum(x * y, dim) / (|x| |y|).
 *
 *     auto s = functional::cosine_similarity(a, b);       // dim = -1
 *     auto t = functional::cosine_similarity(a, b, 0);    // compare along dimension 0
 *
 * Inputs broadcast against each other. The result has the broadcast shape without `dim`,
 * with values in [-1, 1]. A zero vector has cosine 0 (same as loss::cosine_embedding).
 */

#include <cstddef>
#include <limits>

#include <cognitive/tensor/core.hpp>

namespace cognitive::learn::functional {
    template<class T, device::kind D = device::kind::cpu>
    tensor<T, D> cosine_similarity(const tensor<T, D>& x, const tensor<T, D>& y, std::ptrdiff_t dim = -1) {
        const T tiny = T{1e-16};
        const T huge = std::numeric_limits<T>::max();
        const tensor<T, D> norm_x = (x * x).sum(dim).clamp(tiny, huge).sqrt();
        const tensor<T, D> norm_y = (y * y).sum(dim).clamp(tiny, huge).sqrt();
        return (x * y).sum(dim) / (norm_x * norm_y);
    }
}