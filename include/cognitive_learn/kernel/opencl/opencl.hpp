#pragma once

/**
 * @file kernel/opencl/opencl.hpp
 * @brief Kernel lookup for the files in cognitive_learn/kernel/opencl/program/.
 * The directory is the environment variable COGNITIVE_LEARN_OPENCL_KERNEL_DIR, else the one set by CMake.
 */

#include <cognitive/config.hpp>
#if COGNITIVE_HAS_OPENCL

#include <cognitive/kernel/opencl/opencl.hpp>
#include <cstdlib>
#include <string>
#include <type_traits>

namespace cognitive::learn::cl_ops {
    template<class T>
    cognitive::device::opencl::task& kernel(const std::shared_ptr<cognitive::device::opencl::context>& ctx,
                                            const char* file, const char* name) {
        static_assert(std::is_floating_point_v<T>, "this operation needs float or double");
        const char* directory = std::getenv("COGNITIVE_LEARN_OPENCL_KERNEL_DIR");
        std::string options = std::string("-DT=") + cognitive::detail::cl::type_name<T>();
        if constexpr (std::is_same_v<T, double>) options += " -DCOGNITIVE_FP64";
        return cognitive::device::opencl::cached_task(
            ctx, std::string(directory ? directory : COGNITIVE_LEARN_OPENCL_KERNEL_DIR) + "/" + file, name, options);
    }
}
#endif
