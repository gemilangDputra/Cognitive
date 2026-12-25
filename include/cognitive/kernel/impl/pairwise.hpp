#pragma once

#include <array>
#include <concepts>
#include <string_view>
#include <cognitive/autograd/record.hpp>
#include <cognitive/tensor/scalar.hpp>
#include <cognitive/backend/tags.hpp>
#include <cognitive/kernel/native/accumulate.hpp>
#include <cognitive/ops/arithmetic.hpp>
#include <cognitive/backend/elementwise_dispatch.hpp>
#include <cognitive/kernel/native/functors.hpp>
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/properties/is_like_tensor.hpp>
#include <cognitive/tensor/core.hpp>

/**
 * @file pairwise.hpp
 * @brief Implementation behind cognitive/ops/pairwise.hpp: validation, kernel calls, autograd.
 */

namespace cognitive::detail {
    template<backend::selector B, bool Max, typename T>
    tensor<T> pairwise_impl(const tensor<T>& a, const tensor<T>& b, std::string_view where) {
        using op = std::conditional_t<Max, functor::maximum, functor::minimum>;
        tensor<T> out = binary_apply<B>(a, b, op{}, where);
        if constexpr (autograd::differentiable<T>) {
            if (autograd::needs_graph(a, b)) {
                autograd::record(out, Max ? "Maximum" : "Minimum", std::array{&a, &b}, {&a, &b},
                    [a, b, na = a.requires_grad(), nb = b.requires_grad()](const tensor<T>& g) {
                        // share(x, y): 1 if x wins, 0 if y wins, 1/2 on a tie.
                        const auto share = [](const T& x, const T& y) {
                            const T half = static_cast<T>(T{1} / static_cast<T>(2));
                            if constexpr (Max) return y < x ? T{1} : (x < y ? T{} : half);
                            else               return x < y ? T{1} : (y < x ? T{} : half);
                        };
                        autograd::grad_list<T> r(2);
                        if (na) r[0] = sum_to(g * broadcast_map<T>(a, b, share, "backward()"), a.shape());
                        if (nb) r[1] = sum_to(g * broadcast_map<T>(b, a, share, "backward()"), b.shape());
                        return r;
                    });
            }
        }
        return out;
    }
}
