#pragma once

#include <array>
#include <concepts>
#include <string_view>

#include <cognitive/autograd/record.hpp>
#include <cognitive/ops/accumulate.hpp>
#include <cognitive/backend/tags.hpp>
#include <cognitive/ops/elementwise_dispatch.hpp>
#include <cognitive/ops/functors.hpp>
#include <cognitive/properties/is_can_arithmetic.hpp>
#include <cognitive/properties/is_like_tensor.hpp>
#include <cognitive/tensor/declaration.hpp>

/**
 * @file arithmetic.hpp
 * @brief Element-wise `+ - * /` and unary `-`, with broadcasting and autograd.
 *
 * The operators run on `backend::automatic`; `add<B>` / `subtract<B>` /
 * `multiply<B>` / `divide<B>` name a backend (see backend/tags.hpp).
 *
 * An operator exists exactly when the element type supports it. `tensor op
 * scalar` converts the scalar to the element type and uses the same code
 * (a 0-d tensor broadcasts). Results are new contiguous tensors; when an
 * input requires grad (and grad mode is on) the result records the
 * operation, with gradients summed back down to each input's shape.
 */

namespace cognitive {
    namespace detail {
        template<backend::selector B, typename T>
        tensor<T> add_impl(const tensor<T>& a, const tensor<T>& b, std::string_view where) {
            tensor<T> out = binary_apply<B>(a, b, functor::plus{}, where);
            if constexpr (autograd::differentiable<T>) {
                if (autograd::needs_graph(a, b)) {
                    autograd::record(out, "Add", std::array{&a, &b},
                        [sa = a.shape(), sb = b.shape(), na = a.requires_grad(), nb = b.requires_grad()](const tensor<T>& g) {
                            autograd::grad_list<T> r(2);
                            if (na) r[0] = detail::sum_to(g, sa);
                            if (nb) r[1] = detail::sum_to(g, sb);
                            return r;
                        });
                }
            }
            return out;
        }

        template<backend::selector B, typename T>
        tensor<T> sub_impl(const tensor<T>& a, const tensor<T>& b, std::string_view where) {
            tensor<T> out = binary_apply<B>(a, b, functor::minus{}, where);
            if constexpr (autograd::differentiable<T>) {
                if (autograd::needs_graph(a, b)) {
                    autograd::record(out, "Sub", std::array{&a, &b},
                        [sa = a.shape(), sb = b.shape(), na = a.requires_grad(), nb = b.requires_grad()](const tensor<T>& g) {
                            autograd::grad_list<T> r(2);
                            if (na) r[0] = detail::sum_to(g, sa);
                            if (nb) r[1] = detail::sum_to(-g, sb);
                            return r;
                        });
                }
            }
            return out;
        }

        template<backend::selector B, typename T>
        tensor<T> mul_impl(const tensor<T>& a, const tensor<T>& b, std::string_view where) {
            tensor<T> out = binary_apply<B>(a, b, functor::multiplies{}, where);
            if constexpr (autograd::differentiable<T>) {
                if (autograd::needs_graph(a, b)) {
                    autograd::record(out, "Mul", std::array{&a, &b},
                        [a, b, na = a.requires_grad(), nb = b.requires_grad()](const tensor<T>& g) {
                            autograd::grad_list<T> r(2);
                            if (na) r[0] = detail::sum_to(g * b, a.shape());
                            if (nb) r[1] = detail::sum_to(g * a, b.shape());
                            return r;
                        });
                }
            }
            return out;
        }

        template<backend::selector B, typename T>
        tensor<T> div_impl(const tensor<T>& a, const tensor<T>& b, std::string_view where) {
            tensor<T> out = binary_apply<B>(a, b, functor::divides{}, where);
            if constexpr (autograd::differentiable<T>) {
                if (autograd::needs_graph(a, b)) {
                    autograd::record(out, "Div", std::array{&a, &b},
                        [a, b, na = a.requires_grad(), nb = b.requires_grad()](const tensor<T>& g) {
                            autograd::grad_list<T> r(2);
                            if (na) r[0] = detail::sum_to(g / b, a.shape());
                            if (nb) r[1] = detail::sum_to(-((g * a) / (b * b)), b.shape());
                            return r;
                        });
                }
            }
            return out;
        }
    }

    template<typename T> requires properties::can_add<T>
    tensor<T> operator+(const tensor<T>& a, const tensor<T>& b) { return detail::add_impl<backend::automatic>(a, b, "operator+"); }
    template<typename T> requires properties::can_sub<T>
    tensor<T> operator-(const tensor<T>& a, const tensor<T>& b) { return detail::sub_impl<backend::automatic>(a, b, "operator-"); }
    template<typename T> requires properties::can_mul<T>
    tensor<T> operator*(const tensor<T>& a, const tensor<T>& b) { return detail::mul_impl<backend::automatic>(a, b, "operator*"); }
    template<typename T> requires properties::can_div<T>
    tensor<T> operator/(const tensor<T>& a, const tensor<T>& b) { return detail::div_impl<backend::automatic>(a, b, "operator/"); }

    template<typename T> requires properties::can_neg<T>
    tensor<T> operator-(const tensor<T>& a) {
        tensor<T> out = detail::map_apply(a, [](const T& x) { return -x; });
        if constexpr (autograd::differentiable<T>) {
            if (autograd::needs_graph(a)) {
                autograd::record(out, "Neg", std::array{&a}, [](const tensor<T>& g) {
                    autograd::grad_list<T> r;
                    r.emplace_back(-g);
                    return r;
                });
            }
        }
        return out;
    }

    /// Named forms that take a backend: `add<backend::onednn>(a, b)`. The default is `automatic`.
    template<backend::selector B = backend::automatic, typename T> requires properties::can_add<T>
    tensor<T> add(const tensor<T>& a, const tensor<T>& b) { return detail::add_impl<B>(a, b, "add()"); }
    template<backend::selector B = backend::automatic, typename T> requires properties::can_sub<T>
    tensor<T> subtract(const tensor<T>& a, const tensor<T>& b) { return detail::sub_impl<B>(a, b, "subtract()"); }
    template<backend::selector B = backend::automatic, typename T> requires properties::can_mul<T>
    tensor<T> multiply(const tensor<T>& a, const tensor<T>& b) { return detail::mul_impl<B>(a, b, "multiply()"); }
    template<backend::selector B = backend::automatic, typename T> requires properties::can_div<T>
    tensor<T> divide(const tensor<T>& a, const tensor<T>& b) { return detail::div_impl<B>(a, b, "divide()"); }

    /// `tensor op scalar` and `scalar op tensor` (the scalar becomes a 0-d tensor).
#define COGNITIVE_SCALAR_OPERATOR(SYMBOL)                                                          \
    template<typename T, typename S>                                                               \
        requires (!properties::tensor_like<S> && std::convertible_to<S, T> &&                 \
                  requires(const tensor<T>& t) { t SYMBOL t; })                                    \
    tensor<T> operator SYMBOL(const tensor<T>& a, const S& s) {                                    \
        return a SYMBOL tensor<T>::full({}, static_cast<T>(s));                                    \
    }                                                                                              \
    template<typename T, typename S>                                                               \
        requires (!properties::tensor_like<S> && std::convertible_to<S, T> &&                 \
                  requires(const tensor<T>& t) { t SYMBOL t; })                                    \
    tensor<T> operator SYMBOL(const S& s, const tensor<T>& a) {                                    \
        return tensor<T>::full({}, static_cast<T>(s)) SYMBOL a;                                    \
    }

    COGNITIVE_SCALAR_OPERATOR(+)
    COGNITIVE_SCALAR_OPERATOR(-)
    COGNITIVE_SCALAR_OPERATOR(*)
    COGNITIVE_SCALAR_OPERATOR(/)
#undef COGNITIVE_SCALAR_OPERATOR
}
