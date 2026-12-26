#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include <cognitive/log/report.hpp>
#include <cognitive/device/cpu/aligned_deleter.hpp>
#include <cognitive/device/cpu/allocator.hpp>

/**
 * @file storage.hpp
 * @brief Reference-counted, lock-protected buffer shared by tensors and views.
 *
 * Thread-safety model
 * -------------------
 *  - A `storage` is shared (via `std::shared_ptr`) by one tensor and any number
 *    of views. The *only* way to reach its elements is through a
 *    `read_access` or a `write_access`, which hold a reader/writer lock for as
 *    long as they live (RAII).
 *  - Many readers may hold the lock at once; a writer holds it exclusively.
 *  - An access object also keeps the storage alive, so the buffer can never be
 *    freed while a thread is still using it.
 *
 * Version counter
 * ---------------
 *  `version()` grows by one every time write access is requested. Autograd records the version of the tensors a
 *  backward function will read and compares it when the backward runs: an in-place change in between is then an
 *  error instead of a silently wrong gradient (see autograd/node.hpp).
 *
 * Rules (the lock is NOT recursive):
 *  - Never request write access while the same thread holds any access to the
 *    same storage, and never request two accesses to one storage that includes
 *    a write. That self-deadlocks. Keep accesses short-lived.
 *  - Code that needs two tensors at once must lock their storages in a fixed
 *    global order (e.g. by address) and lock a shared storage only once,
 *    because `a` and `b` may be views of the same storage.
 */

namespace cognitive::device::cpu {
    /// Default allocation alignment: one cache line, also good for AVX-512.
    inline constexpr std::size_t default_alignment = 64;

    template<typename T>
    class storage;

    /**
     * @brief Shared (read-only) access to a storage's elements.
     *
     * Obtained from `storage::request_read()`. Movable, not copyable.
     */
    template<typename T>
    class read_access {
    public:
        read_access(read_access&&) noexcept = default;
        read_access(const read_access&) = delete;
        read_access& operator=(const read_access&) = delete;
        read_access& operator=(read_access&&) = delete;

        /// Pointer to the first element of the whole storage (not of a view).
        const T* data() const noexcept { return storage_->raw(); }

        /// Number of elements in the whole storage.
        std::size_t size() const noexcept { return storage_->size(); }

    private:
        friend class storage<T>;

        read_access(std::shared_ptr<storage<T>> owner,
                    std::shared_lock<std::shared_mutex>&& lock)
            : storage_(std::move(owner)), lock_(std::move(lock)) {}

        // Declaration order matters: members are destroyed in reverse, so the
        // lock is released *before* the storage (which owns the mutex) may be
        // freed.
        std::shared_ptr<storage<T>> storage_;
        std::shared_lock<std::shared_mutex> lock_;
    };

    /**
     * @brief Exclusive (read/write) access to a storage's elements.
     *
     * Obtained from `storage::request_write()`. Movable, not copyable.
     */
    template<typename T>
    class write_access {
    public:
        write_access(write_access&&) noexcept = default;
        write_access(const write_access&) = delete;
        write_access& operator=(const write_access&) = delete;
        write_access& operator=(write_access&&) = delete;

        /// Pointer to the first element of the whole storage (not of a view).
        T* data() noexcept { return storage_->raw(); }

        /// Number of elements in the whole storage.
        std::size_t size() const noexcept { return storage_->size(); }

    private:
        friend class storage<T>;

        write_access(std::shared_ptr<storage<T>> owner,
                     std::unique_lock<std::shared_mutex>&& lock)
            : storage_(std::move(owner)), lock_(std::move(lock)) {}

        std::shared_ptr<storage<T>> storage_;
        std::unique_lock<std::shared_mutex> lock_;
    };

    /**
     * @brief Owns an aligned memory buffer and the lock that protects it.
     *
     * Create it with `make_storage` (or `storage::create`); it must always be
     * owned by a `std::shared_ptr`.
     *
     * @tparam T Any element type. Types that are trivially default
     *           constructible (all arithmetic types) are left uninitialised,
     *           like `np.empty`; every other type is value-initialised (so it
     *           must be default constructible) and destroyed with the storage.
     */
    template<typename T>
    class storage : public std::enable_shared_from_this<storage<T>> {
        static_assert(std::is_default_constructible_v<T>,
                      "tensor element type must be default constructible");

        /// Pass-key: only `create()` can build a storage, so every instance
        /// is guaranteed to be owned by a shared_ptr (needed for
        /// shared_from_this()).
        struct create_key {
            explicit create_key() = default;
        };

    public:
        /// Not for direct use; call `storage::create` / `make_storage`.
        storage(create_key, std::size_t size, std::size_t alignment)
            : data_(nullptr, aligned_deleter<T>{alignment}),
              size_(size),
              alignment_(alignment) {
            // Alignment cannot be weaker than T's own, and must be a power of two.
            if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
                log::raise<log::code::alignment_not_pow2>("make_storage()", alignment);
            }
            if (alignment < alignof(T)) {
                log::raise<log::code::alignment_too_small>("make_storage()", alignment, alignof(T));
            }
            if (size > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
                log::raise<log::code::storage_overflow>("make_storage()", size, sizeof(T));
            }

            // The deleter is already attached, so the buffer is released
            // correctly even if something below throws.
            data_.reset(allocate<T>(size, alignment));

            if constexpr (!std::is_trivially_default_constructible_v<T>) {
                // Cleans up the elements already built if one of them throws.
                std::uninitialized_value_construct_n(data_.get(), size);
            }
        }

        ~storage() {
            if constexpr (!std::is_trivially_destructible_v<T>) {
                std::destroy_n(data_.get(), size_);
            }
        }

        storage(const storage&) = delete;
        storage& operator=(const storage&) = delete;

        /// Allocates `size` elements aligned to `alignment` bytes.
        static std::shared_ptr<storage> create(std::size_t size,
                                               std::size_t alignment) {
            return std::make_shared<storage>(create_key{}, size, alignment);
        }

        /// Number of `T` elements in the buffer.
        std::size_t size() const noexcept { return size_; }

        /// Alignment in bytes used to allocate the buffer.
        std::size_t alignment() const noexcept { return alignment_; }

        /// Blocks until shared access is available.
        read_access<T> request_read() {
            // Take the owning pointer first: it cannot fail once the key
            // guarantees shared ownership, and the lock is released by RAII if
            // anything throws.
            auto owner = this->shared_from_this();
            std::shared_lock<std::shared_mutex> lock(mutex_);
            return read_access<T>(std::move(owner), std::move(lock));
        }

        /// Blocks until exclusive access is available. Counts as one modification (see `version()`).
        write_access<T> request_write() {
            auto owner = this->shared_from_this();
            std::unique_lock<std::shared_mutex> lock(mutex_);
            version_.fetch_add(1, std::memory_order_relaxed);
            return write_access<T>(std::move(owner), std::move(lock));
        }

        /// Number of write accesses granted so far: it changes whenever the elements may have changed.
        std::uint64_t version() const noexcept { return version_.load(std::memory_order_relaxed); }

        /// Holds the values of a leaf that requires grad: views of it must not be changed in a recorded graph.
        void set_leaf(bool leaf) noexcept { leaf_ = leaf; }
        bool is_leaf() const noexcept { return leaf_; }

    private:
        friend class read_access<T>;
        friend class write_access<T>;

        /// Raw pointer; only the access classes may hand it out (under lock).
        T* raw() noexcept { return data_.get(); }

        /// Owns the aligned allocation and releases it via aligned_deleter.
        std::unique_ptr<T[], aligned_deleter<T>> data_;
        std::size_t size_;
        std::size_t alignment_;
        std::shared_mutex mutex_;
        std::atomic<std::uint64_t> version_{0};
        std::atomic<bool> leaf_{false};
    };

    /**
     * @brief Allocates an aligned buffer of `size` elements in a shared `storage`.
     *
     * @tparam T Element type to allocate.
     * @param size Number of elements.
     * @param alignment Byte alignment (default: at least one cache line).
     * @return Shared ownership handle to the (uninitialised) `storage<T>`.
     * @throws std::invalid_argument If `alignment < alignof(T)` or is not a power of two.
     * @throws std::length_error If `size * sizeof(T)` overflows.
     * @throws std::bad_alloc If the allocation fails.
     */
    template<typename T>
    std::shared_ptr<storage<T>>
    make_storage(std::size_t size,
                 std::size_t alignment = std::max(alignof(T), default_alignment)) {
        return storage<T>::create(size, alignment);
    }
} // namespace cognitive::device::cpu
