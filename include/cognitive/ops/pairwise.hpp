#pragma once

#include <array>
#include <concepts>
#include <string_view>

#include <cognitive/autograd/record.hpp>
#include <cognitive/core/scalar.hpp>
#include <cognitive/backend/tags.hpp>
#include <cognitive/ops/accumulate.hpp>
#include <cognitive/ops/arithmetic.hpp>
#include <cognitive/ops/elementwise_dispatch.hpp>
#include <cognitive/ops/functors.hpp>
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/properties/is_like_tensor.hpp>
#include <cognitive/tensor/core.hpp>

/**
 * @file pairwise.hpp
 * @brief Element-wise `maximum` and `minimum` of two tensors (or a tensor and a scalar).
 *
 * Unlike `max()` / `min()` (reductions) these keep the shape: the operands
 * broadcast and every element is the larger / smaller of the pair. Only
 * `T < T` is needed. Types with a quiet NaN propagate it like numpy.
 * oneDNN runs them for large packed `float` operands on `automatic`.
 *
 * Gradient: the gradient goes to the operand that won; when the two are equal
 * it is split in half (like PyTorch), then summed back to each operand's shape.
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

namespace cognitive {
    template<backend::selector B = backend::automatic, typename T> requires properties::can_order<T>
    tensor<T> maximum(const tensor<T>& a, const tensor<T>& b) { return detail::pairwise_impl<B, true>(a, b, "maximum()"); }
    template<backend::selector B = backend::automatic, typename T> requires properties::can_order<T>
    tensor<T> minimum(const tensor<T>& a, const tensor<T>& b) { return detail::pairwise_impl<B, false>(a, b, "minimum()"); }

    /// With a scalar: `maximum(x, 0.f)` is `relu`.
    template<backend::selector B = backend::automatic, typename T, typename S>
        requires (!properties::tensor_like<S> && std::convertible_to<S, T> && properties::can_order<T>)
    tensor<T> maximum(const tensor<T>& a, const S& s) { return maximum<B>(a, tensor<T>::full({}, detail::scalar_to<T>(s, "maximum()"))); }
    template<backend::selector B = backend::automatic, typename T, typename S>
        requires (!properties::tensor_like<S> && std::convertible_to<S, T> && properties::can_order<T>)
    tensor<T> maximum(const S& s, const tensor<T>& a) { return maximum<B>(tensor<T>::full({}, detail::scalar_to<T>(s, "maximum()")), a); }
    template<backend::selector B = backend::automatic, typename T, typename S>
        requires (!properties::tensor_like<S> && std::convertible_to<S, T> && properties::can_order<T>)
    tensor<T> minimum(const tensor<T>& a, const S& s) { return minimum<B>(a, tensor<T>::full({}, detail::scalar_to<T>(s, "minimum()"))); }
    template<backend::selector B = backend::automatic, typename T, typename S>
        requires (!properties::tensor_like<S> && std::convertible_to<S, T> && properties::can_order<T>)
    tensor<T> minimum(const S& s, const tensor<T>& a) { return minimum<B>(tensor<T>::full({}, detail::scalar_to<T>(s, "minimum()")), a); }

    template<typename T>
    tensor<T> tensor<T>::maximum(const tensor& other) const requires properties::can_order<T> {
        return cognitive::maximum(*this, other);
    }
    template<typename T>
    tensor<T> tensor<T>::minimum(const tensor& other) const requires properties::can_order<T> {
        return cognitive::minimum(*this, other);
    }
}
