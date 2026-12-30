#pragma once

/**
 * @file activation/relu.hpp
 * @brief Rectified linear unit: `relu(x) = max(x, 0)`.
 *
 *     cognitive::learn::activation::relu(x)
 *     cognitive::learn::activation::relu<backend::native>(x)    a named backend (strict)
 *
 * Element type: a fractional number (same rule as `sqrt`). NaN propagates.
 * Backends: oneDNN (eltwise relu) and Eigen run it on large packed tensors under `automatic`,
 * the generic loop otherwise; `backend::native` is the generic loop.
 * Gradient: 1 where x > 0, else 0.
 */

#include <cognitive/backend/selection.hpp>    // selector, automatic
#include <cognitive/ops/unary_math.hpp>       // detail::math_unary
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/tensor/core.hpp>
#include <cognitive_learn/kernel/impl/activation.hpp>
#include <cognitive_learn/kernel/opencl/activation.hpp>   // empty without OpenCL
#include <cognitive_learn/module.hpp>

namespace cognitive::learn::activation {
    /// `max(x, 0)`. oneDNN (eltwise relu) and Eigen run it on large packed tensors under `automatic`.
    template<backend::selector B = backend::automatic, typename T> requires properties::can_float_math<T>
    tensor<T> relu(const tensor<T>& a) {
        return cognitive::detail::math_unary<B>(a, detail::relu{}, "relu()", "Relu", autograd::saved_values::input,
                                                [](const T& x, const T&) { return T{} < x ? T{1} : T{}; });
    }
}

#if COGNITIVE_HAS_OPENCL
namespace cognitive::learn::activation {
    /// OpenCL form: `maximum` forward, one kernel backward. The backend argument is ignored.
    template<backend::selector B = backend::automatic, typename T> requires properties::can_float_math<T>
    tensor<T, device::kind::opencl> relu(const tensor<T, device::kind::opencl>& a) {
        tensor<T, device::kind::opencl> out = a.detach().maximum(T{0});
        if (autograd::needs_graph(a)) {
            autograd::record(out, "Relu", std::array{&a}, {&a, nullptr}, [x = a.detach()](const tensor<T, device::kind::opencl>& g) {
                autograd::grad_list<T, device::kind::opencl> r;
                r.emplace_back(cl_ops::activation_backward(g, x, "relu_backward"));
                return r;
            });
        }
        return out;
    }
}
#endif
