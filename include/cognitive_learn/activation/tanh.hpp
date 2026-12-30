#pragma once

/**
 * @file activation/tanh.hpp
 * @brief Hyperbolic tangent under the activation name: `tanh(x) = tanh(x)`.
 *
 *     cognitive::learn::activation::tanh(x)
 *
 * The same function (values and gradient) as `cognitive::tanh` (ops/trig.hpp), under its own
 * name so that both can be used side by side in a network definition.
 *
 * Element type: a fractional number (same rule as `sqrt`).
 * Backends: oneDNN (eltwise tanh) and Eigen run it on large packed tensors under `automatic`,
 * the generic loop otherwise; `backend::native` is the generic loop.
 * Gradient: 1 - y^2 (y the output).
 */

#include <cmath>

#include <cognitive/backend/algorithms.hpp>   // eigen_unary, unary_alg
#include <cognitive/backend/selection.hpp>    // selector, automatic
#include <cognitive/ops/unary_extra.hpp>      // functor::detail_extra::apply
#include <cognitive/ops/unary_math.hpp>       // detail::math_unary
#include <cognitive/properties/is_can_math.hpp>
#include <cognitive/tensor/core.hpp>
#include <cognitive_learn/kernel/opencl/activation.hpp>   // empty without OpenCL
#include <cognitive_learn/module.hpp>

namespace cognitive::learn::activation {
    namespace detail {
        /// `tanh` under the activation name: the same kernel as `functor::tanh`.
        struct tanh {
            static constexpr backend::eigen_unary eigen_op = backend::eigen_unary::tanh;
            static constexpr backend::unary_alg alg = backend::unary_alg::tanh;
            template<class T> T operator()(const T& x) const {
                return cognitive::functor::detail_extra::apply(x, [](const auto& v) { return std::tanh(v); });
            }
        };
    }

    /// `tanh` under the activation name (same values and gradient as `cognitive::tanh`). oneDNN
    /// (eltwise tanh) and Eigen run it on large packed tensors under `automatic`.
    template<backend::selector B = backend::automatic, typename T> requires properties::can_float_math<T>
    tensor<T> tanh(const tensor<T>& a) {
        return cognitive::detail::math_unary<B>(a, detail::tanh{}, "tanh()", "Tanh", autograd::saved_values::output,
                                                [](const T&, const T& y) { return static_cast<T>(T{1} - y * y); });
    }
}

#if COGNITIVE_HAS_OPENCL
namespace cognitive::learn::activation {
    /// OpenCL form: `tanh` forward, one kernel backward. The backend argument is ignored.
    template<backend::selector B = backend::automatic, typename T> requires properties::can_float_math<T>
    tensor<T, device::kind::opencl> tanh(const tensor<T, device::kind::opencl>& a) {
        tensor<T, device::kind::opencl> out = a.detach().tanh();
        if (autograd::needs_graph(a)) {
            autograd::record(out, "Tanh", std::array{&a}, {nullptr, &out}, [y = out.detach()](const tensor<T, device::kind::opencl>& g) {
                autograd::grad_list<T, device::kind::opencl> r;
                r.emplace_back(cl_ops::activation_backward(g, y, "tanh_backward"));
                return r;
            });
        }
        return out;
    }
}
#endif
