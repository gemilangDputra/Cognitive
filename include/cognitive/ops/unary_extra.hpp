#pragma once

#include <cmath>
#include <type_traits>

#include <cognitive/kernel/native/unary_extra.hpp>
#include <cognitive/backend/tags.hpp>
#include <cognitive/ops/unary_math.hpp>
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/tensor/core.hpp>

/**
 * @file unary_extra.hpp
 * @brief `cbrt rsqrt reciprocal sigmoid log2 log10 exp2`.
 *
 *     cognitive::rsqrt(x)    x.rsqrt()    x.rsqrt_()      free function, member, in place
 *     cognitive::rsqrt<backend::eigen>(x)                 a named backend (strict)
 *
 * `rsqrt` is `1 / sqrt(x)`, `reciprocal` is `1 / x`, `sigmoid` is `1 / (1 + exp(-x))` (computed so that large
 * |x| does not overflow). Same element-type rule as `sqrt`. `sigmoid` is also the activation of the same name
 * (see cognitive_learn/activation.hpp). oneDNN runs `sigmoid` (eltwise logistic) on large packed `float` tensors. Eigen
 * (float / double, large tensors under `automatic`) runs all of them except `cbrt` and `exp2`, which it has no
 * kernel for: they run on the generic loop, and the explicit `<backend::eigen>` form reports an error. The in-place forms are defined in
 * ops/inplace_math.hpp.
 */

namespace cognitive {
    /// The free function and the member of one operation; `SAVES` says which of `x` / `y` the slope reads (`input`, `output`, `both`, `none`: autograd checks
    /// those for in-place changes), the trailing lambda is the slope `(x, y) -> dy/dx`.
#define COGNITIVE_UNARY_EXTRA(NAME, LABEL, SAVES, ...)                                                                   \
    template<backend::selector B = backend::automatic, typename T> requires properties::can_float_math<T>       \
    tensor<T> NAME(const tensor<T>& a) {                                                                         \
        return detail::math_unary<B>(a, functor::NAME{}, #NAME "()", LABEL,                                     \
                                     autograd::saved_values::SAVES, __VA_ARGS__);                        \
    }                                                                                                            \
    template<typename T> tensor<T> tensor<T>::NAME() const requires properties::can_float_math<T> {              \
        return cognitive::NAME(*this);                                                                           \
    }

    COGNITIVE_UNARY_EXTRA(cbrt, "Cbrt", output, [](const T&, const T& y) { return static_cast<T>(T{1} / (T{3} * y * y)); })
    COGNITIVE_UNARY_EXTRA(rsqrt, "Rsqrt", output, [](const T&, const T& y) { return static_cast<T>(-(y * y * y) / T{2}); })
    COGNITIVE_UNARY_EXTRA(reciprocal, "Reciprocal", output, [](const T&, const T& y) { return static_cast<T>(-(y * y)); })
    COGNITIVE_UNARY_EXTRA(sigmoid, "Sigmoid", output, [](const T&, const T& y) { return static_cast<T>(y * (T{1} - y)); })
    COGNITIVE_UNARY_EXTRA(log2, "Log2", input, [](const T& x, const T&) {
        return static_cast<T>(T{1} / (x * static_cast<T>(0.693147180559945309417L)));
    })
    COGNITIVE_UNARY_EXTRA(log10, "Log10", input, [](const T& x, const T&) {
        return static_cast<T>(T{1} / (x * static_cast<T>(2.30258509299404568402L)));
    })
    COGNITIVE_UNARY_EXTRA(exp2, "Exp2", output, [](const T&, const T& y) { return static_cast<T>(y * static_cast<T>(0.693147180559945309417L)); })
#undef COGNITIVE_UNARY_EXTRA
}
