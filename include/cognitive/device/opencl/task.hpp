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

#include <array>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <utility>

namespace cognitive::device::opencl {
    /// A `__local` kernel argument: `bytes` of memory for every work-group.
    struct local_memory { std::size_t bytes; };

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
            bind(args...);
            if (items == 0) return;
            enqueue(1, &items, nullptr);
        }

        /// The same over 3 dimensions split into work-groups of `local`; each `global` is a multiple of it.
        template<class... Args>
        void run_groups(const std::array<std::size_t, 3>& global, const std::array<std::size_t, 3>& local,
                        const Args&... args) {
            const std::lock_guard<std::mutex> lock(mutex_);
            bind(args...);
            if (global[0] == 0 || global[1] == 0 || global[2] == 0) return;
            enqueue(3, global.data(), local.data());
        }

        /// The largest work-group this kernel can run with on the device of its context.
        std::size_t max_group_size() const {
            std::size_t size = 0;
            check(clGetKernelWorkGroupInfo(kernel_, context_->device().id, CL_KERNEL_WORK_GROUP_SIZE, sizeof size,
                                           &size, nullptr), "clGetKernelWorkGroupInfo");
            return size;
        }

    private:
        template<class... Args>
        void bind(const Args&... args) {
            cl_uint count = 0;
            check(clGetKernelInfo(kernel_, CL_KERNEL_NUM_ARGS, sizeof count, &count, nullptr), "clGetKernelInfo");
            if (count != sizeof...(Args)) {
                log::raise<log::code::opencl_usage>("task::run()", "wrong number of arguments for kernel " + name_);
            }
            cl_uint index = 0;
            (set(index++, args), ...);
        }

        void enqueue(cl_uint dimensions, const std::size_t* global, const std::size_t* local) {
            check(clEnqueueNDRangeKernel(context_->queue(), kernel_, dimensions, nullptr, global, local, 0, nullptr,
                                         nullptr), "clEnqueueNDRangeKernel");
            check(clFlush(context_->queue()), "clFlush");
        }

        void set(cl_uint index, const local_memory& argument) {
            check(clSetKernelArg(kernel_, index, argument.bytes, nullptr), "clSetKernelArg");
        }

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

        void set(cl_uint index, const cl_ulong4& argument) {
            check(clSetKernelArg(kernel_, index, sizeof argument, &argument), "clSetKernelArg");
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
