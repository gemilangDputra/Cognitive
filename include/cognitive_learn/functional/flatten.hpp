#pragma once

/**
 * @file functional/flatten.hpp
 * @brief Merges dimensions `start_dim .. end_dim` into one.
 *
 *     auto y = functional::flatten(x, 1);       // x {N, C, H, W} -> {N, C * H * W}
 *     auto z = functional::flatten(x);          // everything into one dimension
 *
 * Like `x.flatten(start_dim, end_dim)`: a view when it can be one, and a negative dimension counts from the end.
 */

#include <cstddef>

#include <cognitive/tensor/core.hpp>
#include <cognitive_learn/module.hpp>

namespace cognitive::learn::functional {
    template<typename T, device::kind D = device::kind::cpu>
    tensor<T, D> flatten(const tensor<T, D>& x, std::ptrdiff_t start_dim = 0, std::ptrdiff_t end_dim = -1) {
        return x.flatten(start_dim, end_dim);
    }
}
