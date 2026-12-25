#pragma once

#include <array>
#include <cmath>
#include <concepts>
#include <optional>
#include <string_view>
#include <type_traits>

#include <cognitive/kernel/native/power.hpp>
#include <cognitive/autograd/record.hpp>
#include <cognitive/tensor/scalar.hpp>
#include <cognitive/backend/dispatch.hpp>
#include <cognitive/backend/selection.hpp>
#include <cognitive/backend/tags.hpp>
#include <cognitive/kernel/native/accumulate.hpp>
#include <cognitive/ops/arithmetic.hpp>
#include <cognitive/kernel/native/elementwise.hpp>
#include <cognitive/backend/eigen_dispatch.hpp>
#include <cognitive/backend/elementwise_dispatch.hpp>
#include <cognitive/ops/unary_math.hpp>
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/properties/is_like_tensor.hpp>
#include <cognitive/tensor/core.hpp>
#include <cognitive/kernel/impl/power.hpp>

/**
 * @file power.hpp
 * @brief `pow`: element-wise `x ^ e`, with Eigen as an accelerator.
 *
 *     cognitive::pow(x, e)         x.pow(e)            tensor ^ tensor (broadcast)
 *     cognitive::pow(x, 2.0)       x.pow(2.0)          tensor ^ number
 *     cognitive::pow(2.0, e)                           number ^ tensor
 *     cognitive::pow<backend::eigen>(x, e)             a named backend (strict)
 *
 * Backends:
 *
 *   native      the generic loop (`std::pow`), any fractional element type
 *   eigen       Eigen's vectorised `pow` or an error (not compiled in / not
 *               float or double). Broadcast operands are expanded into packed
 *               memory first; a single-value operand is passed as a number
 *   automatic   Eigen for large `float` / `double` tensors (the rules of
 *               backend/eigen_dispatch.hpp), otherwise native; never an error
 *   blas, onednn   always an error: neither has an element-wise `pow` here
 *
 * Element types: a fractional number (same rule as `sqrt` / `exp`). `float`,
 * `double` and `long double` call `std::pow`; any other type goes through
 * `long double`.
 *
 * Gradients (like PyTorch): d/dx = e * x^(e-1), zero where e == 0;
 * d/de = x^e * ln(x), zero where x == 0 and e >= 0. Each is summed back to
 * the shape of its operand.
 */

namespace cognitive {
    template<backend::selector B = backend::automatic, typename T> requires properties::can_float_math<T>
    tensor<T> pow(const tensor<T>& a, const tensor<T>& exponent) { return detail::pow_impl<B>(a, exponent, "pow()"); }

    /// `x ^ number`.
    template<backend::selector B = backend::automatic, typename T, typename S>
        requires (!properties::tensor_like<S> && std::convertible_to<S, T> && properties::can_float_math<T>)
    tensor<T> pow(const tensor<T>& a, const S& exponent) {
        return pow<B>(a, tensor<T>::full({}, detail::scalar_to<T>(exponent, "pow()")));
    }

    /// `number ^ x`.
    template<backend::selector B = backend::automatic, typename T, typename S>
        requires (!properties::tensor_like<S> && std::convertible_to<S, T> && properties::can_float_math<T>)
    tensor<T> pow(const S& base, const tensor<T>& exponent) {
        return pow<B>(tensor<T>::full({}, detail::scalar_to<T>(base, "pow()")), exponent);
    }

    template<typename T>
    tensor<T> tensor<T>::pow(const tensor& exponent) const requires properties::can_float_math<T> {
        return cognitive::pow(*this, exponent);
    }
}
