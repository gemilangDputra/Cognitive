#pragma once

/**
 * @file activation/gelu.hpp
 * @brief Gaussian error linear unit, the exact (erf) form: `gelu(x) = x * Phi(x) = 0.5 x (1 + erf(x / sqrt 2))`.
 *
 *     cognitive::learn::activation::gelu(x)
 *     cognitive::learn::activation::gelu<backend::onednn>(x)    a named backend (strict)
 *
 * Element type: a fractional number (same rule as `sqrt`).
 * Backends: oneDNN (eltwise gelu_erf) runs it on large packed `float` tensors under `automatic`,
 * the generic loop otherwise. There is no Eigen kernel (Eigen has no erf in its core), so an
 * explicit `backend::eigen` reports an error.
 * Gradient: Phi(x) + x phi(x).
 */

#include <cmath>
#include <type_traits>

#include <cognitive/backend/selection.hpp>    // selector, automatic
#include <cognitive/ops/unary_math.hpp>       // detail::math_unary
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/tensor/core.hpp>
#include <cognitive_learn/kernel/impl/activation.hpp>
#include <cognitive_learn/kernel/opencl/activation.hpp>   // empty without OpenCL
#include <cognitive_learn/module.hpp>

namespace cognitive::learn::activation {
    /// Exact GELU, `x * Phi(x)`. oneDNN (eltwise gelu_erf) runs it on large packed `float` tensors under `automatic`.
    template<backend::selector B = backend::automatic, typename T> requires properties::can_float_math<T>
    tensor<T> gelu(const tensor<T>& a) {
        return cognitive::detail::math_unary<B>(a, detail::gelu{}, "gelu()", "Gelu", autograd::saved_values::input, [](const T& x, const T&) {
            // the slope Phi(x) + x phi(x), in the precision of the value (`long double` only when `T` needs it)
            return cognitive::functor::detail_extra::apply(x, [](const auto& v) {
                using F = std::remove_cvref_t<decltype(v)>;
                const F cdf = F{1} / F{2} * (F{1} + std::erf(v / std::sqrt(F{2})));
                const F pdf = std::exp(-v * v / F{2}) * static_cast<F>(0.398942280401432677940L);   // 1 / sqrt(2 pi)
                return cdf + v * pdf;
            });
        });
    }
}

#if COGNITIVE_HAS_OPENCL
namespace cognitive::learn::activation {
    /// OpenCL form: one kernel each way. The backend argument is ignored.
    template<backend::selector B = backend::automatic, typename T> requires properties::can_float_math<T>
    tensor<T, device::kind::opencl> gelu(const tensor<T, device::kind::opencl>& a) {
        tensor<T, device::kind::opencl> out = cl_ops::activation_forward(a.detach(), "gelu_forward");
        if (autograd::needs_graph(a)) {
            autograd::record(out, "Gelu", std::array{&a}, {&a, nullptr}, [x = a.detach()](const tensor<T, device::kind::opencl>& g) {
                autograd::grad_list<T, device::kind::opencl> r;
                r.emplace_back(cl_ops::activation_backward(g, x, "gelu_backward"));
                return r;
            });
        }
        return out;
    }
}
#endif
