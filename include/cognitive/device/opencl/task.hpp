#pragma once

/**
 * @file device/opencl/task.hpp
 * @brief `opencl::task`: one kernel of a `.cl` file, ready to be given work.
 *
 *     opencl::task add(ctx, "basic.cl", "add", "-DT=float");
 *     add.run(n, a, b, out);          // queued; returns before the work is done
 *     auto result = out.read();       // waits
 *
 * Arguments follow the parameter order of the kernel: buffers, or scalars passed by value.
 * A scalar must have exactly the type of the kernel parameter (2.0f for a float).
 */

#include <cognitive/device/opencl/memory.hpp>

#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <utility>

namespace cognitive::device::opencl {
    class task {
    public:
        task(std::shared_ptr<context> ctx, const std::string& file, const std::string& kernel,
             const std::string& options = "")
            : context_(std::move(ctx)), name_(kernel) {
            if (!context_) log::raise<log::code::opencl_usage>("task()", "the context is null");
            cl_int status = CL_SUCCESS;
            kernel_ = clCreateKernel(context_->program(file, options), name_.c_str(), &status);
            check(status, "clCreateKernel");
        }

        task(const task&) = delete;
        task& operator=(const task&) = delete;
        ~task() { if (kernel_) clReleaseKernel(kernel_); }

        const std::shared_ptr<context>& owner() const noexcept { return context_; }

        /// Queues the kernel for `items` work-items (`get_global_id(0)` is 0 .. items - 1).
        /// The caller makes sure every buffer is large enough for the indices the kernel uses.
        template<class... Args>
        void run(std::size_t items, const Args&... args) {
            const std::lock_guard<std::mutex> lock(mutex_);   // clSetKernelArg is not thread safe
            cl_uint count = 0;
            check(clGetKernelInfo(kernel_, CL_KERNEL_NUM_ARGS, sizeof count, &count, nullptr), "clGetKernelInfo");
            if (count != sizeof...(Args)) {
                log::raise<log::code::opencl_usage>("task::run()", "wrong number of arguments for kernel " + name_);
            }
            cl_uint index = 0;
            (set(index++, args), ...);
            if (items == 0) return;
            check(clEnqueueNDRangeKernel(context_->queue(), kernel_, 1, nullptr, &items, nullptr, 0, nullptr,
                                         nullptr), "clEnqueueNDRangeKernel");
            check(clFlush(context_->queue()), "clFlush");
        }

    private:
        template<class T>
        void set(cl_uint index, const buffer<T>& argument) {
            if (argument.owner() != context_) {
                log::raise<log::code::opencl_usage>("task::run()", "a buffer belongs to another context");
            }
            const cl_mem memory = argument.handle();
            check(clSetKernelArg(kernel_, index, sizeof memory, &memory), "clSetKernelArg");
        }

        template<class T>
            requires (std::is_arithmetic_v<T> && !std::is_same_v<T, bool>)
        void set(cl_uint index, const T& argument) {
            check(clSetKernelArg(kernel_, index, sizeof(T), &argument), "clSetKernelArg");
        }

        void set(cl_uint index, const cl_ulong8& argument) {
            check(clSetKernelArg(kernel_, index, sizeof argument, &argument), "clSetKernelArg");
        }

        std::shared_ptr<context> context_;
        std::string name_;
        cl_kernel kernel_ = nullptr;
        std::mutex mutex_;
    };
}
