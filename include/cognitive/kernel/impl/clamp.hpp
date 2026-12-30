#pragma once

#include <array>
#include <limits>
#include <type_traits>
#include <cognitive/autograd/record.hpp>
#include <cognitive/backend/tags.hpp>
#include <cognitive/ops/arithmetic.hpp>
#include <cognitive/backend/elementwise_dispatch.hpp>
#include <cognitive/kernel/native/functors.hpp>
#include <cognitive/ops/pairwise.hpp>
#include <cognitive/properties/is_can_cast.hpp>
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/tensor/core.hpp>

/**
 * @file clamp.hpp
 * @brief Implementation behind cognitive/ops/clamp.hpp: validation, kernel calls, autograd.
 */

namespace cognitive::detail {
    /// `min(max(x, lo), hi)`; either bound may be skipped. `Alg`: use oneDNN's clip when both are given.
    template<backend::selector B, bool HasLo, bool HasHi, typename T>
    tensor<T> clamp_impl(const tensor<T>& a, const T& lo, const T& hi, std::string_view where) {
        const functor::clamp_to<T, HasLo, HasHi> fwd{lo, hi};
        float alpha = 0, beta = 0;
        if constexpr (HasLo && HasHi && properties::can_cast<T, float>) {
            alpha = static_cast<float>(lo);
            beta = static_cast<float>(hi);
        }
        const backend::unary_alg alg = (HasLo && HasHi && !(hi < lo)) ? backend::unary_alg::clip : backend::unary_alg::none;
        tensor<T> out = unary_apply<B>(a, fwd, alg, where, alpha, beta);

        if constexpr (autograd::differentiable<T>) {
            if (autograd::needs_graph(a)) {
                autograd::record(out, "Clamp", std::array{&a}, {&a}, [a, lo, hi](const tensor<T>& g) {
                    const auto inside = [&](const T& x, const T&) {
                        bool in = true;
                        if constexpr (HasLo) in = in && !(x < lo);
                        if constexpr (HasHi) in = in && !(hi < x);
                        return in ? T{1} : T{};
                    };
                    autograd::grad_list<T> r;
                    r.emplace_back(gradient_product<B>(g, broadcast_map<T>(a, a, inside, "backward()")));
                    return r;
                });
            }
        }
        return out;
    }
}
