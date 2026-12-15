#pragma once

#include <array>
#include <cmath>
#include <concepts>
#include <optional>
#include <string_view>
#include <type_traits>

#include <cognitive/autograd/record.hpp>
#include <cognitive/core/scalar.hpp>
#include <cognitive/backend/dispatch.hpp>
#include <cognitive/backend/selection.hpp>
#include <cognitive/backend/tags.hpp>
#include <cognitive/ops/accumulate.hpp>
#include <cognitive/ops/arithmetic.hpp>
#include <cognitive/ops/elementwise.hpp>
#include <cognitive/ops/eigen_dispatch.hpp>
#include <cognitive/ops/elementwise_dispatch.hpp>
#include <cognitive/ops/unary_math.hpp>
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/properties/is_like_tensor.hpp>
#include <cognitive/tensor/core.hpp>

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
 *               ops/eigen_dispatch.hpp), otherwise native; never an error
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

namespace cognitive::functor {
    struct power {
        static constexpr backend::eigen_binary eigen_op = backend::eigen_binary::pow;
        template<class T> T operator()(const T& x, const T& e) const {
            if constexpr (std::is_floating_point_v<T>) return static_cast<T>(std::pow(x, e));
            else return static_cast<T>(std::pow(static_cast<long double>(x), static_cast<long double>(e)));
        }
    };
}

namespace cognitive::detail {
    /// d(x^e)/dx = e * x^(e-1); zero for e == 0 so that 0^0 does not give 0 * inf.
    struct power_dx {
        template<class T> T operator()(const T& x, const T& e) const {
            if (e == T{}) return T{};
            return static_cast<T>(e * functor::power{}(x, static_cast<T>(e - T{1})));
        }
    };

    /// d(x^e)/de = x^e * ln(x); zero where x == 0 and e >= 0.
    struct power_de {
        template<class T> T operator()(const T& x, const T& e) const {
            if (x == T{} && !(e < T{})) return T{};
            return static_cast<T>(functor::power{}(x, e) * functor::log{}(x));
        }
    };

    /// `out = a ^ b` after broadcasting, on backend `B` (no autograd).
    template<backend::selector B, typename T>
    tensor<T> power_apply(const tensor<T>& a, const tensor<T>& b, std::string_view where) {
        if constexpr (std::same_as<B, backend::blas> || std::same_as<B, backend::onednn> || std::same_as<B, backend::lapack>) {
            if constexpr (!backend::compiled_in<B>) {
                backend::detail_dispatch::not_compiled<B>(where);
            } else {
                backend::detail_dispatch::unsupported<B>(where, "pow", "it has no element-wise power routine");
            }
        } else {
            if constexpr (!std::same_as<B, backend::native>) {   // eigen or automatic
                if (auto fast = eigen_binary_apply<std::same_as<B, backend::eigen>, T, functor::power>(a, b, where)) {
                    return std::move(*fast);
                }
            }
            backend::note(backend::kind::native);
            return broadcast_map<T>(a, b, functor::power{}, where);
        }
    }

    template<backend::selector B, typename T>
    tensor<T> pow_impl(const tensor<T>& a, const tensor<T>& b, std::string_view where) {
        tensor<T> out = power_apply<B>(a, b, where);
        if constexpr (autograd::differentiable<T>) {
            if (autograd::needs_graph(a, b)) {
                autograd::record(out, "Pow", std::array{&a, &b}, {&a, &b},
                    [a, b, na = a.requires_grad(), nb = b.requires_grad()](const tensor<T>& g) {
                        autograd::grad_list<T> r(2);
                        if (na) r[0] = sum_to(g * broadcast_map<T>(a, b, power_dx{}, "backward()"), a.shape());
                        if (nb) r[1] = sum_to(g * broadcast_map<T>(a, b, power_de{}, "backward()"), b.shape());
                        return r;
                    });
            }
        }
        return out;
    }
}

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
