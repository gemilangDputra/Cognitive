#pragma once

#include <cognitive_learn/module.hpp>

/**
 * @file kernel/eigen/softplus_eigen.hpp
 * @brief Eigen softplus kernel, built from Eigen's array operations (Eigen has no softplus of its own).
 */

#include <algorithm>
#include <cstddef>

#include <cognitive/kernel/eigen/eigen.hpp>

#if COGNITIVE_HAS_EIGEN
namespace cognitive::backend {
    /// `out[i] = max(in[i], 0) + log1p(exp(-|in[i]|))` for `n` packed values. `in` and `out` may be the same array.
    template<class T>
    void softplus_eigen(const T* in, T* out, std::size_t n) {
        constexpr std::size_t block = 512;
        using array = Eigen::Array<T, Eigen::Dynamic, 1, 0, block, 1>;   // on the stack
        for (std::size_t first = 0; first < n; first += block) {
            const auto size = static_cast<Eigen::Index>(std::min(block, n - first));
            const array x = Eigen::Map<const array>(in + first, size);
            // log1p(z) as log(u) z / (u - 1) with u = 1 + z: keeps the precision of small z and, unlike Eigen's
            // log1p, is built only from operations that Eigen vectorizes
            const array z = (-x.abs()).exp();
            const array u = z + T{1};
            Eigen::Map<array>(out + first, size) =
                (x != x).select(x, x.max(T{}) + (u == T{1}).select(z, u.log() * z / (u - T{1})));   // NaN stays NaN
        }
    }
}
#endif
