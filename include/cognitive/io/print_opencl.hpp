#pragma once

/**
 * @file io/print_opencl.hpp
 * @brief `std::cout << gpu_tensor;`. Waits for the queued work, copies the elements to the host and prints
 *        them like a CPU tensor. Included by tensor/tensor_opencl.hpp.
 */

// Empty in builds without OpenCL, so the header still compiles on its own.
#include <cognitive/config.hpp>
#if COGNITIVE_HAS_OPENCL

#include <cognitive/io/print.hpp>
#include <cognitive/tensor/tensor_opencl.hpp>

namespace cognitive {
    template<typename T>
    std::ostream& operator<<(std::ostream& os, const tensor<T, device::kind::opencl>& t) {
        const auto host = t.to_host();   // packed: it has its own strides
        if (t.size() == 0) return detail::print_tensor(os, t, static_cast<const T*>(nullptr), host.stride(), 0);
        const auto access = host.request_read();
        return detail::print_tensor(os, t, access.data(), host.stride(), host.offset());
    }
}
#endif
