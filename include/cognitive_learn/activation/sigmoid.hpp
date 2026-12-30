#pragma once

/**
 * @file activation/sigmoid.hpp
 * @brief Logistic sigmoid: `sigmoid(x) = 1 / (1 + exp(-x))`.
 *
 *     cognitive::learn::activation::sigmoid(x)
 *     cognitive::learn::activation::sigmoid<backend::eigen>(x)    a named backend (strict)
 *     cognitive::learn::activation::sigmoid_(x)                   in place, returns `x`
 *
 * Element type: a fractional number (same rule as `sqrt`). A large |x| does not overflow.
 * Backends: oneDNN (eltwise logistic) and Eigen run it on large packed tensors under `automatic`,
 * the generic loop otherwise; `backend::native` is the generic loop.
 * Gradient: y (1 - y) (y the output).
 */

#include <cognitive/backend/selection.hpp>    // selector, automatic
#include <cognitive/ops/inplace_math.hpp>     // detail::inplace_access
#include <cognitive/ops/unary_math.hpp>       // detail::math_unary
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/tensor/core.hpp>
#include <cognitive_learn/kernel/impl/activation.hpp>
#include <cognitive_learn/kernel/opencl/activation.hpp>   // empty without OpenCL
#include <cognitive_learn/module.hpp>

namespace cognitive::learn::activation {
    /// Logistic sigmoid. oneDNN (eltwise logistic) and Eigen run it on large packed tensors under `automatic`.
    template<backend::selector B = backend::automatic, typename T> requires properties::can_float_math<T>
    tensor<T> sigmoid(const tensor<T>& a) {
        return cognitive::detail::math_unary<B>(a, detail::sigmoid{}, "sigmoid()", "Sigmoid", autograd::saved_values::output,
                                                [](const T&, const T& y) { return static_cast<T>(y * (T{1} - y)); });
    }

    /// `x = sigmoid(x)` in place: same contract as `x.exp_()` (nothing is recorded for autograd).
    template<typename T> requires properties::can_float_math<T>
    tensor<T>& sigmoid_(tensor<T>& x) {
        cognitive::detail::inplace_access::unary(x, detail::sigmoid{}, "sigmoid_()");
        return x;
    }
}

#if COGNITIVE_HAS_OPENCL
namespace cognitive::learn::activation {
    /// OpenCL form: one kernel each way. The backend argument is ignored.
    template<backend::selector B = backend::automatic, typename T> requires properties::can_float_math<T>
    tensor<T, device::kind::opencl> sigmoid(const tensor<T, device::kind::opencl>& a) {
        tensor<T, device::kind::opencl> out = cl_ops::activation_forward(a.detach(), "sigmoid_forward");
        if (autograd::needs_graph(a)) {
            autograd::record(out, "Sigmoid", std::array{&a}, {nullptr, &out}, [y = out.detach()](const tensor<T, device::kind::opencl>& g) {
                autograd::grad_list<T, device::kind::opencl> r;
                r.emplace_back(cl_ops::activation_backward(g, y, "sigmoid_backward"));
                return r;
            });
        }
        return out;
    }
}
#endif
