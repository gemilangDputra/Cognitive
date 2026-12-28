#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

#include <cognitive/kernel/native/linalg_batch.hpp>
#include <cognitive/autograd/record.hpp>
#include <cognitive/ops/arithmetic.hpp>
#include <cognitive/ops/linalg.hpp>
#include <cognitive/backend/linalg_common.hpp>
#include <cognitive/ops/linalg_results.hpp>
#include <cognitive/ops/matmul.hpp>
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/kernel/impl/lstsq.hpp>

/**
 * @file lstsq.hpp
 * @brief Least squares: the minimum-norm `x` that minimises `||a x - b||` (numpy `lstsq`).
 *
 *     lstsq(a, b)          a.lstsq(b)        -> lstsq_result{solution, residuals, rank, singular_values}
 *     lstsq(a, b, rcond)                        singular values <= rcond * s_max count as 0
 *
 * `a` is `m x n` (any leading dimensions are a batch); `b` is `m x r` with the same batch, or a vector for a
 * 2-d `a`. `residuals` are the squared 2-norms of `b - a x`, one per column of `b`, and are always given.
 * The default `rcond` is `eps * max(m, n)`. Solved through the SVD, so rank-deficient problems are fine and
 * the backends are those of `svd`. `solution` carries a gradient; its backward needs `a` of full rank.
 */

namespace cognitive {
    template<backend::selector B = backend::automatic, typename T, device::kind D> requires properties::can_float_math<T>
    lstsq_result<T, D> lstsq(const tensor<T, D>& a, const tensor<T, D>& b) {
        return detail::lstsq_impl<B>(a, b, std::optional<T>{}, "lstsq()");
    }

    template<backend::selector B = backend::automatic, typename T, device::kind D> requires properties::can_float_math<T>
    lstsq_result<T, D> lstsq(const tensor<T, D>& a, const tensor<T, D>& b, std::type_identity_t<T> rcond) {
        return detail::lstsq_impl<B>(a, b, std::optional<T>{rcond}, "lstsq()");
    }

    template<typename T> lstsq_result<T> tensor<T>::lstsq(const tensor& b) const requires properties::can_float_math<T> { return cognitive::lstsq(*this, b); }
}
