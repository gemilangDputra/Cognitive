#pragma once

/**
 * @file device/opencl/memory.hpp
 * @brief `opencl::buffer<T>`: elements in device memory.
 *
 *     opencl::buffer<float> x(ctx, host);      // allocate and copy host -> device
 *     std::vector<float> back = x.read();      // waits, then copies device -> host
 */

#include <cognitive/device/opencl/context.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace cognitive::device::opencl {
    /// Owns one `cl_mem`. Movable, not copyable. A buffer of size 0 allocates nothing.
    template<class T>
    class buffer {
        static_assert(std::is_arithmetic_v<T> && !std::is_same_v<T, bool> && !std::is_same_v<T, long double>,
                      "OpenCL buffers hold arithmetic types (not bool, not long double)");

    public:
        buffer(std::shared_ptr<context> ctx, std::size_t size) : context_(std::move(ctx)), size_(size) {
            if (!context_) log::raise<log::code::opencl_usage>("buffer()", "the context is null");
            if (size_ > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
                log::raise<log::code::opencl_usage>("buffer()", "the size in bytes overflows");
            }
            if (size_ == 0) return;
            cl_int status = CL_SUCCESS;
            memory_ = clCreateBuffer(context_->handle(), CL_MEM_READ_WRITE, size_ * sizeof(T), nullptr, &status);
            check(status, "clCreateBuffer");
        }

        buffer(std::shared_ptr<context> ctx, const std::vector<T>& host) : buffer(std::move(ctx), host.size()) {
            write(host);
        }

        buffer(buffer&& other) noexcept
            : context_(std::move(other.context_)),
              memory_(std::exchange(other.memory_, nullptr)),
              size_(std::exchange(other.size_, 0)),
              version_(other.version_.load(std::memory_order_relaxed)) {}

        buffer& operator=(buffer&& other) noexcept {
            if (this != &other) {
                release();
                context_ = std::move(other.context_);
                memory_ = std::exchange(other.memory_, nullptr);
                size_ = std::exchange(other.size_, 0);
                version_.store(other.version_.load(std::memory_order_relaxed), std::memory_order_relaxed);
            }
            return *this;
        }

        buffer(const buffer&) = delete;
        buffer& operator=(const buffer&) = delete;
        ~buffer() { release(); }

        std::size_t size() const noexcept { return size_; }
        cl_mem handle() const noexcept { return memory_; }
        const std::shared_ptr<context>& owner() const noexcept { return context_; }

        /// Autograd's change counter: whoever overwrites values that may be in use calls `mark_modified()`.
        std::uint64_t version() const noexcept { return version_.load(std::memory_order_relaxed); }
        void mark_modified() noexcept { version_.fetch_add(1, std::memory_order_relaxed); }

        /// Copies `host` (exactly `size()` elements) to the device and returns when it is done.
        void write(const std::vector<T>& host) {
            if (host.size() != size_) {
                log::raise<log::code::opencl_usage>("buffer::write()", "the host data has another size");
            }
            if (size_ == 0) return;
            check(clEnqueueWriteBuffer(context_->queue(), memory_, CL_TRUE, 0, size_ * sizeof(T), host.data(),
                                       0, nullptr, nullptr), "clEnqueueWriteBuffer");
        }

        /// Queues `count` copies of `value` from element `first` on; returns without waiting.
        void fill(std::size_t first, std::size_t count, const T& value) {
            if (first > size_ || count > size_ - first) {
                log::raise<log::code::opencl_usage>("buffer::fill()", "the range is outside the buffer");
            }
            if (count == 0) return;
            check(clEnqueueFillBuffer(context_->queue(), memory_, &value, sizeof(T), first * sizeof(T),
                                      count * sizeof(T), 0, nullptr, nullptr), "clEnqueueFillBuffer");
            check(clFlush(context_->queue()), "clFlush");
        }

        /// Waits for the queued tasks and copies the elements to the host.
        std::vector<T> read() const {
            std::vector<T> host(size_);
            if (size_ == 0) return host;
            check(clEnqueueReadBuffer(context_->queue(), memory_, CL_TRUE, 0, size_ * sizeof(T), host.data(),
                                      0, nullptr, nullptr), "clEnqueueReadBuffer");
            return host;
        }

        /// Waits for the queued tasks and copies `count` elements starting at `first`.
        std::vector<T> read(std::size_t first, std::size_t count) const {
            if (first > size_ || count > size_ - first) {
                log::raise<log::code::opencl_usage>("buffer::read()", "the range is outside the buffer");
            }
            std::vector<T> host(count);
            if (count == 0) return host;
            check(clEnqueueReadBuffer(context_->queue(), memory_, CL_TRUE, first * sizeof(T), count * sizeof(T),
                                      host.data(), 0, nullptr, nullptr), "clEnqueueReadBuffer");
            return host;
        }

    private:
        void release() noexcept {
            if (memory_) clReleaseMemObject(memory_);   // OpenCL frees it after the queued tasks that use it
            memory_ = nullptr;
        }

        std::shared_ptr<context> context_;
        cl_mem memory_ = nullptr;
        std::size_t size_ = 0;
        std::atomic<std::uint64_t> version_{0};
    };
}
