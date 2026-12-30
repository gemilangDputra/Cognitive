#pragma once

#include <array>
#include <type_traits>

#include <cognitive/autograd/record.hpp>
#include <cognitive/backend/dispatch.hpp>
#include <cognitive/backend/tags.hpp>
#include <cognitive/kernel/native/accumulate.hpp>
#include <cognitive/geometry/matmul_plan.hpp>
#include <cognitive/tensor/paired_read.hpp>
#include <cognitive/tensor/core.hpp>

/**
 * @file matmul.hpp
 * @brief `a.matmul(b)` / `cognitive::matmul(a, b)`: kernel choice and autograd.
 *
 * Shape rules are in matmul_plan.hpp. Kernel choice (see backend/dispatch.hpp):
 *
 *     a.matmul(b)                          the default: backend::automatic
 *     cognitive::matmul(a, b)              the same
 *     cognitive::matmul<backend::blas>(a, b)   a named backend (strict: error if it cannot run)
 *
 * `automatic` uses BLAS for float/double when it is compiled in, enabled and
 * can take the operand layouts, then oneDNN for large float products, and
 * otherwise (and for every other element type) the native kernel.
 */

namespace cognitive {
    template<typename T>
    tensor<T> tensor<T>::matmul(const tensor& other) const
        requires (properties::can_add<T> && properties::can_mul<T>)
    {
        return matmul<backend::automatic>(other);
    }

    template<typename T>
    template<backend::selector B>
    tensor<T> tensor<T>::matmul(const tensor& other) const
        requires (properties::can_add<T> && properties::can_mul<T>)
    {
        const auto plan = detail::make_matmul_plan(shape(), stride(), other.shape(), other.stride(), "matmul()");
        tensor out = empty(plan.out_shape);
        if (out.size() > 0) {
            const detail::paired_read<T> in(*this, other);
            auto write = out.request_write();
            backend::run_matmul<B>(plan, in.a() + offset(), in.b() + other.offset(), write.data(), "matmul()");
        }

        if constexpr (autograd::differentiable<T>) {
            if (autograd::needs_graph(*this, other)) {
                autograd::record(out, "MatMul", std::array{this, &other},
                    {other.requires_grad() ? this : nullptr, requires_grad() ? &other : nullptr},
                    [a = *this, b = other, na = requires_grad(), nb = other.requires_grad()](const tensor& g) {
                        autograd::grad_list<T> r(2);
                        const bool av = a.ndim() == 1, bv = b.ndim() == 1;

                        // Work with matrices: a -> (.., M, K), b -> (.., K, N), g -> (.., M, N).
                        const tensor a2 = av ? a.unsqueeze(0) : a;
                        const tensor b2 = bv ? b.unsqueeze(-1) : b;
                        tensor g2 = g;
                        if (av) g2 = g2.unsqueeze(static_cast<std::ptrdiff_t>(g2.ndim() - (bv ? 0 : 1)));
                        if (bv) g2 = g2.unsqueeze(static_cast<std::ptrdiff_t>(g2.ndim()));

                        // The gradient products run on the backend of the forward one.
                        const auto product = [&](const tensor& x, const tensor& y) {
                            if constexpr (std::same_as<B, backend::automatic>) {
                                return x.matmul(y);
                            } else {
                                if (g.size() == 0) return x.matmul(y);   // no forward kernel ran
                                return x.template matmul<B>(y);
                            }
                        };
                        // A named backend may refuse an expanded (stride 0) gradient, as sum() hands one out.
                        if constexpr (!std::same_as<B, backend::automatic>) g2 = detail::packed(g2);

                        if (na) {
                            tensor ga = detail::sum_to(product(g2, b2.transpose(-2, -1)), a2.shape());
                            r[0] = av ? ga.squeeze(0) : ga;
                        }
                        if (nb) {
                            tensor gb = detail::sum_to(product(a2.transpose(-2, -1), g2), b2.shape());
                            r[1] = bv ? gb.squeeze(-1) : gb;
                        }
                        return r;
                    });
            }
        }
        return out;
    }

    /// Matrix product; see geometry/matmul_plan.hpp for the shape rules.
    template<typename T>
        requires (properties::can_add<T> && properties::can_mul<T>)
    tensor<T> matmul(const tensor<T>& a, const tensor<T>& b) { return a.matmul(b); }

    /// Matrix product on a named backend: `matmul<backend::blas>(a, b)`.
    template<backend::selector B, typename T>
        requires (properties::can_add<T> && properties::can_mul<T>)
    tensor<T> matmul(const tensor<T>& a, const tensor<T>& b) { return a.template matmul<B>(b); }
}
