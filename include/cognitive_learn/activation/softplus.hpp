#pragma once

/**
 * @file activation/softplus.hpp
 * @brief Softplus, a smooth relu: `softplus(x) = log(1 + exp(x))`.
 *
 *     cognitive::learn::activation::softplus(x)
 *     cognitive::learn::activation::softplus<backend::onednn>(x)    a named backend (strict)
 *     cognitive::learn::activation::softplus_(x)                    in place, returns `x`
 *
 * Element type: a fractional number (same rule as `sqrt`). A large |x| does not overflow.
 * Backends: under `automatic`, oneDNN (eltwise soft_relu, float) or Eigen run it on large packed
 * tensors, the generic loop otherwise. OpenCL tensors run kernel/opencl/program/activation.cl.
 * Gradient: sigmoid(x).
 */

#include <array>
#include <concepts>

#include <cognitive/autograd/record.hpp>
#include <cognitive/backend/elementwise_dispatch.hpp>   // detail::unary_apply
#include <cognitive/backend/selection.hpp>    // selector, automatic
#include <cognitive/ops/inplace_math.hpp>     // detail::inplace_access
#include <cognitive/ops/arithmetic.hpp>       // g * slope
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/tensor/core.hpp>
#include <cognitive/tensor/tensor_opencl.hpp>   // empty without OpenCL
#include <cognitive_learn/kernel/impl/activation.hpp>   // sigmoid, the slope
#include <cognitive_learn/kernel/impl/softplus.hpp>
#include <cognitive_learn/kernel/opencl/activation.hpp>   // empty without OpenCL
#include <cognitive_learn/module.hpp>

namespace cognitive::learn::activation {
    /// `log(1 + exp(x))`. oneDNN or Eigen run it on large packed tensors under `automatic`.
    template<backend::selector B = backend::automatic, typename T> requires properties::can_float_math<T>
    tensor<T> softplus(const tensor<T>& a) {
        tensor<T> out = detail::softplus_apply<B>(a, "softplus()");

        if constexpr (autograd::differentiable<T>) {
            if (autograd::needs_graph(a)) {
                autograd::record(out, "Softplus", std::array{&a}, {&a, nullptr}, [a](const tensor<T>& g) {
                    // the slope is sigmoid(x); it and the product run on the backend of the forward call
                    const tensor<T> slope = cognitive::detail::unary_apply<B>(a, detail::sigmoid{}, backend::unary_alg::none,
                                                                              "softplus()");
                    autograd::grad_list<T> r;
                    r.emplace_back(cognitive::detail::gradient_product<B>(g, slope));
                    return r;
                });
            }
        }
        return out;
    }

    /// `x = softplus(x)` in place: same contract as `x.exp_()` (nothing is recorded for autograd).
    template<typename T> requires properties::can_float_math<T>
    tensor<T>& softplus_(tensor<T>& x) {
        cognitive::detail::inplace_access::unary(x, detail::softplus{}, "softplus_()");
        return x;
    }
}

#if COGNITIVE_HAS_OPENCL
namespace cognitive::learn::activation {
    /// OpenCL form: one kernel each way. The backend argument is ignored.
    template<backend::selector B = backend::automatic, typename T> requires properties::can_float_math<T>
    tensor<T, device::kind::opencl> softplus(const tensor<T, device::kind::opencl>& a) {
        tensor<T, device::kind::opencl> out = cl_ops::activation_forward(a.detach(), "softplus_forward");
        if (autograd::needs_graph(a)) {
            autograd::record(out, "Softplus", std::array{&a}, {&a, nullptr}, [x = a.detach()](const tensor<T, device::kind::opencl>& g) {
                autograd::grad_list<T, device::kind::opencl> r;
                r.emplace_back(cl_ops::activation_backward(g, x, "softplus_backward"));
                return r;
            });
        }
        return out;
    }
}
#endif
