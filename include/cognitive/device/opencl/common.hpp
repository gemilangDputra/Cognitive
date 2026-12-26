#pragma once

/**
 * @file device/opencl/common.hpp
 * @brief The OpenCL header and error checking shared by device/opencl/.
 */

#include <cognitive/config.hpp>

#if !COGNITIVE_HAS_OPENCL
#error "OpenCL is not enabled: configure with -DCOGNITIVE_USE_OPENCL=ON"
#endif

#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 120
#endif
#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif

#include <cognitive/log/report.hpp>

namespace cognitive::device::opencl {
    /// Raises `opencl_call` unless `status` is CL_SUCCESS.
    inline void check(cl_int status, const char* where) {
        if (status != CL_SUCCESS) log::raise<log::code::opencl_call>(where, status);
    }
}
