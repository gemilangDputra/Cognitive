#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>

#include <cognitive/kernel/native/linalg_batch.hpp>
#include <cognitive/autograd/record.hpp>
#include <cognitive/ops/linalg.hpp>
#include <cognitive/backend/linalg_common.hpp>
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/kernel/impl/matrix_properties.hpp>

/**
 * @file matrix_properties.hpp
 * @brief `trace`, `rank` and `cond` of the matrices in the last two dimensions.
 *
 *     trace(a)        a.trace()      sum of the main diagonal (rectangular matrices too); differentiable
 *     rank(a)         a.rank()       singular values above `max(m, n) eps s_max`, or above `tolerance`
 *     cond(a)         a.cond()       2-norm condition number s_max / s_min
 *
 * `rank` and `cond` come from the singular values, so they follow the `svd` backends. `cond` of a matrix whose
 * smallest singular value is exactly 0 is +infinity: that is the correct answer, not an overflow. A matrix
 * that is singular only up to rounding gives a very large finite number.
 */

namespace cognitive {
    template<typename T, device::kind D> requires properties::can_add<T>
    tensor<T, D> trace(const tensor<T, D>& a) { return detail::trace_impl(a, "trace()"); }

    template<backend::selector B = backend::automatic, typename T, device::kind D> requires properties::can_float_math<T>
    tensor<std::int64_t, D> rank(const tensor<T, D>& a) { return detail::rank_impl<B>(a, std::optional<T>{}, "rank()"); }

    template<backend::selector B = backend::automatic, typename T, device::kind D> requires properties::can_float_math<T>
    tensor<std::int64_t, D> rank(const tensor<T, D>& a, std::type_identity_t<T> tolerance) {
        return detail::rank_impl<B>(a, std::optional<T>{tolerance}, "rank()");
    }

    template<backend::selector B = backend::automatic, typename T, device::kind D> requires properties::can_float_math<T>
    tensor<T, D> cond(const tensor<T, D>& a) { return detail::cond_impl<B>(a, "cond()"); }

    template<typename T> tensor<T> tensor<T>::trace() const requires properties::can_add<T> { return cognitive::trace(*this); }
    template<typename T> tensor<std::int64_t> tensor<T>::rank() const requires properties::can_float_math<T> { return cognitive::rank(*this); }
    template<typename T> tensor<std::int64_t> tensor<T>::rank(const T& tolerance) const requires properties::can_float_math<T> { return cognitive::rank(*this, tolerance); }
    template<typename T> tensor<T> tensor<T>::cond() const requires properties::can_float_math<T> { return cognitive::cond(*this); }
}
