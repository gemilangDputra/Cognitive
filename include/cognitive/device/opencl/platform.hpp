#pragma once

/**
 * @file device/opencl/platform.hpp
 * @brief Lists the OpenCL devices of every platform and picks one.
 *
 *     for (const auto& d : opencl::devices()) std::cout << d.platform_name << ": " << d.name << '\n';
 *     auto gpu = opencl::select(opencl::device_type::gpu);
 */

#include <cognitive/device/opencl/common.hpp>

#include <string>
#include <vector>

namespace cognitive::device::opencl {
    /// `any` prefers a GPU and takes whatever else there is.
    enum class device_type { any, gpu, cpu };

    struct device_info {
        cl_platform_id platform = nullptr;
        cl_device_id id = nullptr;
        cl_device_type type = 0;
        std::string platform_name;
        std::string name;
        std::string version;   ///< e.g. "OpenCL 3.0 ..."
        std::string extensions;
        cl_uint compute_units = 1;
        cl_ulong local_memory = 0;   ///< bytes of `__local` memory per work-group
    };

    namespace detail {
        /// Reads a string property: `query(size, buffer, &size_needed)`.
        template<class Query>
        std::string info_string(Query query, const char* where) {
            std::size_t size = 0;
            check(query(0, nullptr, &size), where);
            std::string text(size, '\0');
            check(query(size, text.data(), nullptr), where);
            while (!text.empty() && text.back() == '\0') text.pop_back();
            return text;
        }
    }

    /// Every device of every platform. Empty when no driver is installed.
    inline std::vector<device_info> devices() {
        std::vector<device_info> found;
        cl_uint platform_count = 0;
        const cl_int status = clGetPlatformIDs(0, nullptr, &platform_count);
        if (status == -1001 /* CL_PLATFORM_NOT_FOUND_KHR */ || platform_count == 0) return found;
        check(status, "clGetPlatformIDs");
        std::vector<cl_platform_id> platforms(platform_count);
        check(clGetPlatformIDs(platform_count, platforms.data(), nullptr), "clGetPlatformIDs");

        for (const cl_platform_id platform : platforms) {
            cl_uint count = 0;
            const cl_int s = clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, 0, nullptr, &count);
            if (s == CL_DEVICE_NOT_FOUND || count == 0) continue;
            check(s, "clGetDeviceIDs");
            std::vector<cl_device_id> ids(count);
            check(clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, count, ids.data(), nullptr), "clGetDeviceIDs");

            const std::string platform_name = detail::info_string(
                [&](std::size_t n, char* p, std::size_t* need) {
                    return clGetPlatformInfo(platform, CL_PLATFORM_NAME, n, p, need);
                }, "clGetPlatformInfo");
            for (const cl_device_id id : ids) {
                const auto text = [&](cl_device_info what) {
                    return detail::info_string([&](std::size_t n, char* p, std::size_t* need) {
                        return clGetDeviceInfo(id, what, n, p, need);
                    }, "clGetDeviceInfo");
                };
                device_info d;
                d.platform = platform;
                d.id = id;
                check(clGetDeviceInfo(id, CL_DEVICE_TYPE, sizeof d.type, &d.type, nullptr), "clGetDeviceInfo");
                check(clGetDeviceInfo(id, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof d.compute_units, &d.compute_units, nullptr),
                      "clGetDeviceInfo");
                check(clGetDeviceInfo(id, CL_DEVICE_LOCAL_MEM_SIZE, sizeof d.local_memory, &d.local_memory, nullptr),
                      "clGetDeviceInfo");
                d.platform_name = platform_name;
                d.name = text(CL_DEVICE_NAME);
                d.version = text(CL_DEVICE_VERSION);
                d.extensions = text(CL_DEVICE_EXTENSIONS);
                found.push_back(std::move(d));
            }
        }
        return found;
    }

    /// The first device of the requested type.
    inline device_info select(device_type wanted = device_type::any) {
        const std::vector<device_info> all = devices();
        for (const device_info& d : all) {
            if (wanted == device_type::cpu ? (d.type & CL_DEVICE_TYPE_CPU) != 0
                                           : (d.type & CL_DEVICE_TYPE_GPU) != 0) return d;
        }
        if (wanted == device_type::any && !all.empty()) return all.front();
        log::raise<log::code::opencl_no_device>("opencl::select()", wanted == device_type::gpu ? "gpu"
                                                : wanted == device_type::cpu ? "cpu" : "any");
    }
}
