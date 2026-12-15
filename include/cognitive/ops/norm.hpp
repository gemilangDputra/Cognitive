#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <string_view>

#include <cognitive/autograd/record.hpp>
#include <cognitive/ops/arithmetic.hpp>
#include <cognitive/ops/elementwise.hpp>
#include <cognitive/ops/power.hpp>
#include <cognitive/ops/reduce.hpp>
#include <cognitive/ops/reduce_dim.hpp>
#include <cognitive/ops/unary_math.hpp>
#include <cognitive/shape/validate.hpp>
#include <cognitive/tensor/core.hpp>

/**
 * @file norm.hpp
 * @brief `norm(p)`, `length()`, `distance(other, p)`: vector norms over everything or along one dimension.
 *
 *     p = 2        sqrt(sum x^2)                   Euclidean length (`length()`)
 *     p = 1        sum |x|
 *     p = +inf     largest |x|       p = -inf   smallest |x|   (an empty input is an error)
 *     p = 0        number of nonzero elements
 *     other p      (sum |x|^p)^(1/p)
 *
 * A NaN anywhere gives NaN. The element type is a fractional number (same rule as `sqrt`). `distance(b, p)` is
 * `norm(*this - b, p)`, broadcast like `-`.
 *
 * Gradients, like PyTorch: where the norm is 0 the gradient is 0; `p = 2` gives `x / norm`, `p = 1` gives
 * `sign(x)`, `+-inf` splits `sign(x)` evenly between the elements that tie for the extreme, `p = 0` gives 0,
 * any other `p` gives `sign(x) |x|^(p-1) / norm^(p-1)`.
 */

namespace cognitive::detail {
    /// Running p-norm of a stream of elements.
    template<typename T>
    struct norm_accumulator {
        double p;
        bool extreme_mode, largest;
        T acc{};
        bool any = false;

        explicit norm_accumulator(double p_) : p(p_), extreme_mode(std::isinf(p_)), largest(p_ > 0) {}

        void add(const T& x) {
            const T v = functor::abs{}(x);
            if (extreme_mode) {
                if (!any) { acc = v; any = true; }
                else if (v != v) acc = v;                                   // NaN wins
                else if (acc == acc && (largest ? acc < v : v < acc)) acc = v;
            } else if (p == 0.0) {
                if (x != T{}) acc = static_cast<T>(acc + T{1});
            } else if (p == 1.0) {
                acc = static_cast<T>(acc + v);
            } else if (p == 2.0) {
                acc = static_cast<T>(acc + v * v);
            } else {
                acc = static_cast<T>(acc + functor::power{}(v, static_cast<T>(p)));
            }
        }

        T result(std::string_view where, const std::string& shape) const {
            if (extreme_mode) {
                if (!any) log::raise<log::code::reduce_empty>(where, shape);
                return acc;
            }
            if (p == 0.0 || p == 1.0) return acc;
            if (p == 2.0) return functor::sqrt{}(acc);
            return functor::power{}(acc, static_cast<T>(1.0 / p));
        }
    };

    /// d(norm)/dx at one element, given the norm `y` (not used for the infinity norms, see `norm_extreme_mask`).
    template<typename T>
    struct norm_slope {
        double p;
        T operator()(const T& x, const T& y) const {
            if (y == T{}) return T{};
            const T sign = x < T{} ? static_cast<T>(-T{1}) : (T{} < x ? T{1} : T{});
            if (p == 2.0) return static_cast<T>(x / y);
            if (p == 1.0) return sign;
            if (p == 0.0) return T{};
            const T q = static_cast<T>(p - 1.0);
            return static_cast<T>(sign * functor::power{}(functor::abs{}(x), q) / functor::power{}(y, q));
        }
    };

    /// `sign(x)` where `|x|` equals the norm `y` (the elements that tie for the extreme), else 0.
    template<typename T>
    struct norm_extreme_sign {
        T operator()(const T& x, const T& y) const {
            if (!(functor::abs{}(x) == y)) return T{};
            return x < T{} ? static_cast<T>(-T{1}) : (T{} < x ? T{1} : T{});
        }
    };
    template<typename T>
    struct norm_extreme_tie {
        T operator()(const T& x, const T& y) const { return functor::abs{}(x) == y ? T{1} : T{}; }
    };

    template<typename T>
    tensor<T> norm_impl(const tensor<T>& a, double p, bool by_dim, std::ptrdiff_t dim, bool keepdim, std::string_view where) {
        std::size_t d = 0;
        tensor<T> out = [&] {
            if (!by_dim) {
                norm_accumulator<T> acc(p);
                const auto in = a.request_read();
                for_each_offset(a.shape(), [&](std::size_t i) { acc.add(in.data()[i]); },
                                operand{&a.stride(), a.offset()});
                return tensor<T>::full({}, acc.result(where, shape_text(a.shape())));
            }
            d = shape::normalize_dim(dim, a.ndim(), where);
            return reduce_dim<T>(a, d, keepdim, [&](const T* first, std::size_t step, std::size_t n) {
                norm_accumulator<T> acc(p);
                for (std::size_t k = 0; k < n; ++k) acc.add(first[k * step]);
                return acc.result(where, shape_text(a.shape()));
            });
        }();

        if constexpr (autograd::differentiable<T>) {
            if (autograd::needs_graph(a)) {
                autograd::record(out, "Norm", std::array{&a}, {&a, &out},
                                 [a, y = out.detach(), p, by_dim, d, keepdim](const tensor<T>& g) {
                    // `y` and `g` take the shape of `a` once the reduced dimension is put back as size 1.
                    const tensor<T> yk = (by_dim && !keepdim) ? y.unsqueeze(static_cast<std::ptrdiff_t>(d)) : y;
                    const tensor<T> gk = (by_dim && !keepdim) ? g.unsqueeze(static_cast<std::ptrdiff_t>(d)) : g;
                    tensor<T> slope = tensor<T>::zeros({});
                    if (std::isinf(p)) {
                        const tensor<T> sign = broadcast_map<T>(a, yk, norm_extreme_sign<T>{}, "backward()");
                        const tensor<T> tie = broadcast_map<T>(a, yk, norm_extreme_tie<T>{}, "backward()");
                        const tensor<T> ties = by_dim ? tie.sum(static_cast<std::ptrdiff_t>(d), true) : tie.sum();
                        slope = sign / ties;
                    } else {
                        slope = broadcast_map<T>(a, yk, norm_slope<T>{p}, "backward()");
                    }
                    autograd::grad_list<T> r;
                    r.emplace_back(gk * slope);
                    return r;
                });
            }
        }
        return out;
    }
}

namespace cognitive {
    template<typename T>
    tensor<T> tensor<T>::norm(double p) const requires properties::can_float_math<T> {
        return detail::norm_impl(*this, p, false, 0, false, "norm()");
    }
    template<typename T>
    tensor<T> tensor<T>::norm(double p, std::ptrdiff_t dim, bool keepdim) const requires properties::can_float_math<T> {
        return detail::norm_impl(*this, p, true, dim, keepdim, "norm()");
    }
    template<typename T>
    tensor<T> tensor<T>::length() const requires properties::can_float_math<T> {
        return detail::norm_impl(*this, 2.0, false, 0, false, "length()");
    }
    template<typename T>
    tensor<T> tensor<T>::length(std::ptrdiff_t dim, bool keepdim) const requires properties::can_float_math<T> {
        return detail::norm_impl(*this, 2.0, true, dim, keepdim, "length()");
    }
    template<typename T>
    tensor<T> tensor<T>::distance(const tensor& other, double p) const requires properties::can_float_math<T> {
        return detail::norm_impl(*this - other, p, false, 0, false, "distance()");
    }
    template<typename T>
    tensor<T> tensor<T>::distance(const tensor& other, double p, std::ptrdiff_t dim, bool keepdim) const
        requires properties::can_float_math<T> {
        return detail::norm_impl(*this - other, p, true, dim, keepdim, "distance()");
    }
}
