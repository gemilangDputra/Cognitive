#pragma once

#include <cmath>
#include <type_traits>

#include <cognitive/backend/tags.hpp>
#include <cognitive/ops/unary_math.hpp>
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/tensor/core.hpp>

/**
 * @file trig.hpp
 * @brief `sin cos tan asin acos atan sinh cosh tanh asinh acosh atanh`.
 *
 *     cognitive::sin(x)    x.sin()    x.sin_()        free function, member, in place
 *     cognitive::sin<backend::eigen>(x)               a named backend (strict)
 *
 * Radians. `asin` / `acos` / `atanh` give NaN outside their domain and `acosh` below 1, like `<cmath>`.
 * The element type is a fractional number (same rule as `sqrt`); `float`, `double` and `long double` call
 * `std::`, any other type goes through `long double`. Eigen (float / double, large tensors under
 * `automatic`) runs all of them. The gradient is the usual derivative (see the slope next to each).
 * The in-place forms are defined in ops/inplace_math.hpp.
 */

namespace cognitive::functor {
#define COGNITIVE_STD_FUNCTOR(NAME)                                                                \
    struct NAME {                                                                                  \
        static constexpr backend::eigen_unary eigen_op = backend::eigen_unary::NAME;               \
        template<class T> T operator()(const T& x) const {                                         \
            if constexpr (std::is_floating_point_v<T>) return static_cast<T>(std::NAME(x));        \
            else return static_cast<T>(std::NAME(static_cast<long double>(x)));                    \
        }                                                                                          \
    };
    COGNITIVE_STD_FUNCTOR(sin)
    COGNITIVE_STD_FUNCTOR(cos)
    COGNITIVE_STD_FUNCTOR(tan)
    COGNITIVE_STD_FUNCTOR(asin)
    COGNITIVE_STD_FUNCTOR(acos)
    COGNITIVE_STD_FUNCTOR(atan)
    COGNITIVE_STD_FUNCTOR(sinh)
    COGNITIVE_STD_FUNCTOR(cosh)
    COGNITIVE_STD_FUNCTOR(tanh)
    COGNITIVE_STD_FUNCTOR(asinh)
    COGNITIVE_STD_FUNCTOR(acosh)
    COGNITIVE_STD_FUNCTOR(atanh)
#undef COGNITIVE_STD_FUNCTOR
}

namespace cognitive {
    /// The free function and the member of one operation; `SAVES` says which of `x` / `y` the slope reads (`input`, `output`, `both`, `none`: autograd checks
    /// those for in-place changes), the trailing lambda is the slope `(x, y) -> dy/dx`.
#define COGNITIVE_TRIG(NAME, LABEL, SAVES, ...)                                                                          \
    template<backend::selector B = backend::automatic, typename T> requires properties::can_float_math<T>       \
    tensor<T> NAME(const tensor<T>& a) {                                                                         \
        return detail::math_unary<B>(a, functor::NAME{}, #NAME "()", LABEL,                                     \
                                     autograd::saved_values::SAVES, __VA_ARGS__);                        \
    }                                                                                                            \
    template<typename T> tensor<T> tensor<T>::NAME() const requires properties::can_float_math<T> {              \
        return cognitive::NAME(*this);                                                                           \
    }

    COGNITIVE_TRIG(sin, "Sin", input,  [](const T& x, const T&) { return functor::cos{}(x); })
    COGNITIVE_TRIG(cos, "Cos", input,  [](const T& x, const T&) { return static_cast<T>(-functor::sin{}(x)); })
    COGNITIVE_TRIG(tan, "Tan", output,  [](const T&, const T& y) { return static_cast<T>(T{1} + y * y); })
    COGNITIVE_TRIG(asin, "Asin", input, [](const T& x, const T&) { return static_cast<T>(T{1} / functor::sqrt{}(static_cast<T>(T{1} - x * x))); })
    COGNITIVE_TRIG(acos, "Acos", input, [](const T& x, const T&) { return static_cast<T>(-(T{1} / functor::sqrt{}(static_cast<T>(T{1} - x * x)))); })
    COGNITIVE_TRIG(atan, "Atan", input, [](const T& x, const T&) { return static_cast<T>(T{1} / (T{1} + x * x)); })
    COGNITIVE_TRIG(sinh, "Sinh", input, [](const T& x, const T&) { return functor::cosh{}(x); })
    COGNITIVE_TRIG(cosh, "Cosh", input, [](const T& x, const T&) { return functor::sinh{}(x); })
    COGNITIVE_TRIG(tanh, "Tanh", output, [](const T&, const T& y) { return static_cast<T>(T{1} - y * y); })
    COGNITIVE_TRIG(asinh, "Asinh", input, [](const T& x, const T&) { return static_cast<T>(T{1} / functor::sqrt{}(static_cast<T>(x * x + T{1}))); })
    COGNITIVE_TRIG(acosh, "Acosh", input, [](const T& x, const T&) {
        return static_cast<T>(T{1} / (functor::sqrt{}(static_cast<T>(x - T{1})) * functor::sqrt{}(static_cast<T>(x + T{1}))));
    })
    COGNITIVE_TRIG(atanh, "Atanh", input, [](const T& x, const T&) { return static_cast<T>(T{1} / (T{1} - x * x)); })
#undef COGNITIVE_TRIG
}
