#pragma once

/**
 * @file kernel/opencl/rows.hpp
 * @brief Rows of a matrix on the device (queued, no autograd).
 */

#include <cognitive_learn/kernel/opencl/opencl.hpp>
#if COGNITIVE_HAS_OPENCL

#include <cognitive/tensor/tensor_opencl.hpp>
#include <cstddef>
#include <cstdint>

namespace cognitive::learn::cl_ops {
    /// `{ids.size(), width}`: row `ids[i]` of the `{rows, width}` matrix. A row that does not exist is NaN.
    template<class T>
    tensor<T, device::kind::opencl> take_rows(const tensor<T, device::kind::opencl>& matrix,
                                              const tensor<std::int64_t, device::kind::opencl>& ids) {
        using G = tensor<T, device::kind::opencl>;
        const G a = matrix.packed();
        const auto picked = ids.packed();
        const std::size_t width = a.shape()[1];
        G out = G::empty_on(a.context(), shape_t{picked.size(), width});
        if (out.size() != 0) {
            kernel<T>(out.context(), "rows.cl", "take_rows").run(out.size(), a.cl_buffer(), picked.cl_buffer(),
                out.cl_buffer(), static_cast<cl_ulong>(a.shape()[0]), static_cast<cl_ulong>(width));
        }
        return out;
    }

    /// `{rows, width}` of zeros with row `i` of `values` added to row `ids[i]`; `skip` receives nothing.
    template<class T>
    tensor<T, device::kind::opencl> add_rows(const tensor<std::int64_t, device::kind::opencl>& ids,
                                             const tensor<T, device::kind::opencl>& values,
                                             std::size_t rows, std::int64_t skip = -1) {
        using G = tensor<T, device::kind::opencl>;
        const G a = values.packed();
        const auto picked = ids.packed();
        G out = G::empty_on(a.context(), shape_t{rows, a.shape()[1]});
        out.fill(T{});
        if (a.size() != 0 && out.size() != 0) {
            kernel<T>(out.context(), "rows.cl", "add_rows").run(a.size(), a.cl_buffer(), picked.cl_buffer(),
                out.cl_buffer(), static_cast<cl_ulong>(rows), static_cast<cl_ulong>(a.shape()[1]),
                static_cast<cl_long>(skip));
        }
        return out;
    }
}
#endif
