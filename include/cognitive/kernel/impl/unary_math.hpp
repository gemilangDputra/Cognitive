#pragma once

#include <array>
#include <cmath>
#include <limits>
#include <string_view>
#include <type_traits>
#include <cognitive/kernel/native/unary_math.hpp>
#include <cognitive/autograd/record.hpp>
#include <cognitive/backend/tags.hpp>
#include <cognitive/ops/arithmetic.hpp>
#include <cognitive/backend/elementwise_dispatch.hpp>
#include <cognitive/kernel/native/functors.hpp>
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/properties/numeric_traits.hpp>
#include <cognitive/tensor/core.hpp>

/**
 * @file unary_math.hpp
 * @brief Implementation behind cognitive/ops/unary_math.hpp: validation, kernel calls, autograd.
 */

namespace cognitive::detail {
    /**
     * @brief `out = fwd(a)` on backend `B`, recorded for autograd.
     *
     * `slope(x, y)` is the derivative at input `x` with output `y`, element by element. `saved` says which of
     * the two it reads, so only those are checked for in-place changes before the backward runs.
     */
    template<backend::selector B, typename T, typename Fwd, typename Slope>
    tensor<T> math_unary(const tensor<T>& a, Fwd fwd, std::string_view where, const char* name,
                         autograd::saved_values saved, Slope slope) {
        tensor<T> out = unary_apply<B>(a, fwd, functor::unary_alg_of<Fwd>(), where);
        if constexpr (autograd::differentiable<T>) {
            if (autograd::needs_graph(a)) {
                const bool read_x = saved == autograd::saved_values::input || saved == autograd::saved_values::both;
                const bool read_y = saved == autograd::saved_values::output || saved == autograd::saved_values::both;
                autograd::record(out, name, std::array{&a}, {read_x ? &a : nullptr, read_y ? &out : nullptr},
                                 [a, y = out.detach(), slope](const tensor<T>& g) {
                    autograd::grad_list<T> r;
                    r.emplace_back(gradient_product<B>(g, broadcast_map<T>(a, y, slope, "backward()")));
                    return r;
                });
            }
        }
        return out;
    }
}
