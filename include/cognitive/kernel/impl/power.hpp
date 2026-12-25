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

/**
 * @file power.hpp
 * @brief Implementation behind cognitive/ops/power.hpp: validation, kernel calls, autograd.
 */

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
