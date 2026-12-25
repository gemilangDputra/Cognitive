#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <string_view>

#include <cognitive/autograd/record.hpp>
#include <cognitive/ops/arithmetic.hpp>
#include <cognitive/kernel/native/elementwise.hpp>
#include <cognitive/ops/power.hpp>
#include <cognitive/ops/reduce.hpp>
#include <cognitive/kernel/native/reduce_dim.hpp>
#include <cognitive/ops/unary_math.hpp>
#include <cognitive/geometry/validate.hpp>
#include <cognitive/tensor/core.hpp>
#include <cognitive/kernel/impl/norm.hpp>

/**
 * @file norm.hpp
 * @brief `norm(p)`, `length()`, `distance(other, p)`: vector norms over everything or along one dimension.
 *
 *     p = 2        sqrt(sum x^2)                   Euclidean length (`length()`)
 *     p = 1        sum |x|
 *     p = +inf     largest |x|       p = -inf   smallest |x|   (an empty input is an error)
 *     p = 0        number of nonzero elements
 *     other p      (sum |x|^p)^(1/p)
 *
 * A NaN anywhere gives NaN. The element type is a fractional number (same rule as `sqrt`). `distance(b, p)` is
 * `norm(*this - b, p)`, broadcast like `-`.
 *
 * Gradients, like PyTorch: where the norm is 0 the gradient is 0; `p = 2` gives `x / norm`, `p = 1` gives
 * `sign(x)`, `+-inf` splits `sign(x)` evenly between the elements that tie for the extreme, `p = 0` gives 0,
 * any other `p` gives `sign(x) |x|^(p-1) / norm^(p-1)`.
 */

namespace cognitive {
    template<typename T>
    tensor<T> tensor<T>::norm(double p) const requires properties::can_float_math<T> {
        return detail::norm_impl(*this, p, false, 0, false, "norm()");
    }
    template<typename T>
    tensor<T> tensor<T>::norm(double p, std::ptrdiff_t dim, bool keepdim) const requires properties::can_float_math<T> {
        return detail::norm_impl(*this, p, true, dim, keepdim, "norm()");
    }
    template<typename T>
    tensor<T> tensor<T>::length() const requires properties::can_float_math<T> {
        return detail::norm_impl(*this, 2.0, false, 0, false, "length()");
    }
    template<typename T>
    tensor<T> tensor<T>::length(std::ptrdiff_t dim, bool keepdim) const requires properties::can_float_math<T> {
        return detail::norm_impl(*this, 2.0, true, dim, keepdim, "length()");
    }
    template<typename T>
    tensor<T> tensor<T>::distance(const tensor& other, double p) const requires properties::can_float_math<T> {
        return detail::norm_impl(*this - other, p, false, 0, false, "distance()");
    }
    template<typename T>
    tensor<T> tensor<T>::distance(const tensor& other, double p, std::ptrdiff_t dim, bool keepdim) const
        requires properties::can_float_math<T> {
        return detail::norm_impl(*this - other, p, true, dim, keepdim, "distance()");
    }
}
