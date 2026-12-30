#pragma once

/**
 * @file kernel/opencl/activation.hpp
 * @brief Runs the dedicated activation kernels of program/activation.cl (queued, no autograd).
 *
 * How an activation picks its OpenCL path:
 *   1. a dedicated kernel here, when it replaces several passes of tensor operations:
 *      sigmoid, softplus, gelu, and the backward of relu, sigmoid, tanh, softplus, gelu;
 *   2. else the existing tensor operation: the forward of relu (`maximum`) and tanh, and softmax.
 */

#include <cognitive_learn/kernel/opencl/opencl.hpp>
#if COGNITIVE_HAS_OPENCL

#include <cognitive/tensor/tensor_opencl.hpp>

namespace cognitive::learn::cl_ops {
    /// `x` when it is one packed row-major run (at any offset), else a packed copy.
    template<class T>
    tensor<T, device::kind::opencl> as_run(const tensor<T, device::kind::opencl>& x) {
        const auto row_major = cognitive::contiguous_stride(x.shape(), cognitive::layout::row_major);
        return cognitive::detail::cl::same_packing(x.shape(), x.stride(), row_major) ? x : x.packed();
    }

    /// `kernel(x)` element by element, in one pass.
    template<class T>
    tensor<T, device::kind::opencl> activation_forward(const tensor<T, device::kind::opencl>& x, const char* name) {
        using G = tensor<T, device::kind::opencl>;
        const G in = as_run(x);
        G out = G::empty_on(in.context(), in.shape());
        if (out.size() != 0) {
            kernel<T>(out.context(), "activation.cl", name).run(out.size(), in.cl_buffer(),
                static_cast<cl_ulong>(in.offset()), out.cl_buffer());
        }
        return out;
    }

    /// `g * slope(saved)` element by element, in one pass. `g` and `saved` have the same shape.
    template<class T>
    tensor<T, device::kind::opencl> activation_backward(const tensor<T, device::kind::opencl>& g,
                                                        const tensor<T, device::kind::opencl>& saved, const char* name) {
        using G = tensor<T, device::kind::opencl>;
        const G a = as_run(g), s = as_run(saved);
        G out = G::empty_on(s.context(), s.shape());
        if (out.size() != 0) {
            kernel<T>(out.context(), "activation.cl", name).run(out.size(), a.cl_buffer(),
                static_cast<cl_ulong>(a.offset()), s.cl_buffer(), static_cast<cl_ulong>(s.offset()), out.cl_buffer());
        }
        return out;
    }
}
#endif
