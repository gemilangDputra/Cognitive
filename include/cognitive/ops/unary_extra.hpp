#pragma once

#include <cmath>
#include <type_traits>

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

namespace cognitive::functor {
    namespace detail_extra {
        /// `f(x)` in `T` for the built-in floating types, in `long double` for any other fractional type.
        template<class T, class F>
        T apply(const T& x, F f) {
            if constexpr (std::is_floating_point_v<T>) return static_cast<T>(f(x));
            else return static_cast<T>(f(static_cast<long double>(x)));
        }
    }

#define COGNITIVE_STD_FUNCTOR(NAME)                                                                \
    struct NAME {                                                                                  \
        static constexpr backend::eigen_unary eigen_op = backend::eigen_unary::NAME;               \
        template<class T> T operator()(const T& x) const {                                         \
            return detail_extra::apply(x, [](const auto& v) { return std::NAME(v); });             \
        }                                                                                          \
    };
    COGNITIVE_STD_FUNCTOR(cbrt)
    COGNITIVE_STD_FUNCTOR(log2)
    COGNITIVE_STD_FUNCTOR(log10)
    COGNITIVE_STD_FUNCTOR(exp2)
#undef COGNITIVE_STD_FUNCTOR

    struct rsqrt {
        static constexpr backend::eigen_unary eigen_op = backend::eigen_unary::rsqrt;
        template<class T> T operator()(const T& x) const {
            return detail_extra::apply(x, [](const auto& v) { return std::remove_cvref_t<decltype(v)>{1} / std::sqrt(v); });
        }
    };
    struct reciprocal {
        static constexpr backend::eigen_unary eigen_op = backend::eigen_unary::reciprocal;
        template<class T> T operator()(const T& x) const {
            return detail_extra::apply(x, [](const auto& v) { return std::remove_cvref_t<decltype(v)>{1} / v; });
        }
    };
    struct sigmoid {
        static constexpr backend::eigen_unary eigen_op = backend::eigen_unary::sigmoid;
        static constexpr backend::unary_alg alg = backend::unary_alg::logistic;
        template<class T> T operator()(const T& x) const {
            return detail_extra::apply(x, [](const auto& v) {
                using F = std::remove_cvref_t<decltype(v)>;
                if (v >= F{0}) return F{1} / (F{1} + std::exp(-v));
                const F e = std::exp(v);                                   // never overflows; NaN stays NaN
                return e / (F{1} + e);
            });
        }
    };
}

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
