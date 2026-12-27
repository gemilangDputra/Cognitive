#pragma once

/**
 * @file device/opencl/context.hpp
 * @brief One device with its context, in-order command queue and compiled programs.
 *
 * Always held by `std::shared_ptr`: every buffer and task keeps its context alive, so the
 * order in which they are destroyed does not matter. The shared default one is in runtime.hpp.
 */

#include <filesystem>
#include <cognitive/device/opencl/common.hpp>
#include <cognitive/device/opencl/platform.hpp>

#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <utility>

namespace cognitive::device::opencl {
    class context {
        struct key { explicit key() = default; };

    public:
        static std::shared_ptr<context> create(const device_info& device) {
            auto c = std::make_shared<context>(key{}, device);
            cl_int status = CL_SUCCESS;
            const cl_context_properties properties[] = {
                CL_CONTEXT_PLATFORM, reinterpret_cast<cl_context_properties>(device.platform), 0};
            c->context_ = clCreateContext(properties, 1, &c->device_.id, nullptr, nullptr, &status);
            check(status, "clCreateContext");
            c->queue_ = clCreateCommandQueue(c->context_, c->device_.id, 0, &status);
            check(status, "clCreateCommandQueue");
            return c;
        }
        static std::shared_ptr<context> create(device_type wanted = device_type::any) {
            return create(select(wanted));
        }

        /// Not for direct use; call `create`.
        context(key, device_info device) : device_(std::move(device)) {}
        context(const context&) = delete;
        context& operator=(const context&) = delete;

        /// Waits for the queued work, then releases. Errors are ignored: a destructor must not throw.
        ~context() {
            if (queue_) clFinish(queue_);
            for (auto& entry : programs_) clReleaseProgram(entry.second);
            if (queue_) clReleaseCommandQueue(queue_);
            if (context_) clReleaseContext(context_);
        }

        const device_info& device() const noexcept { return device_; }
        cl_context handle() const noexcept { return context_; }
        cl_command_queue queue() const noexcept { return queue_; }

        /// Blocks until every task given so far has run.
        void finish() const { check(clFinish(queue_), "clFinish"); }

        /// Compiles `file` with `options`, once for each source text and options.
        cl_program program(const std::string& file, const std::string& options) {
            const std::string source = read_source(file);
            std::string cache_key = options;
            cache_key.push_back('\0');
            cache_key += source;

            const std::lock_guard<std::mutex> lock(mutex_);
            if (const auto hit = programs_.find(cache_key); hit != programs_.end()) return hit->second;

            const char* text = source.c_str();
            const std::size_t length = source.size();
            cl_int status = CL_SUCCESS;
            const cl_program built = clCreateProgramWithSource(context_, 1, &text, &length, &status);
            check(status, "clCreateProgramWithSource");
            status = clBuildProgram(built, 1, &device_.id, options.c_str(), nullptr, nullptr);
            if (status != CL_SUCCESS) {
                std::size_t size = 0;
                clGetProgramBuildInfo(built, device_.id, CL_PROGRAM_BUILD_LOG, 0, nullptr, &size);
                std::string build_log(size, '\0');
                clGetProgramBuildInfo(built, device_.id, CL_PROGRAM_BUILD_LOG, size, build_log.data(), nullptr);
                clReleaseProgram(built);
                log::raise<log::code::opencl_build>("context::program()", file, build_log.c_str());
            }
            programs_.emplace(std::move(cache_key), built);
            return built;
        }

        /// Text of a kernel file: an absolute path as it is, a plain name from the kernel
        /// directory (environment COGNITIVE_OPENCL_KERNEL_DIR, else the one set by CMake).
        static std::string read_source(const std::string& file) {
            std::string path = file;
            if (!std::filesystem::path(path).is_absolute()) {
                const char* directory = std::getenv("COGNITIVE_OPENCL_KERNEL_DIR");
                path = std::string(directory ? directory : COGNITIVE_OPENCL_KERNEL_DIR) + "/" + file;
            }
            std::ifstream in(path, std::ios::binary);
            if (!in) log::raise<log::code::opencl_source>("context::read_source()", path);
            std::ostringstream text;
            text << in.rdbuf();
            return text.str();
        }

    private:
        device_info device_;
        cl_context context_ = nullptr;
        cl_command_queue queue_ = nullptr;
        std::mutex mutex_;
        std::map<std::string, cl_program> programs_;
    };
}
