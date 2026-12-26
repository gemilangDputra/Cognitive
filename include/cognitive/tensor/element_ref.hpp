#pragma once

#include <cstddef>
#include <memory>
#include <ostream>
#include <utility>

#include <cognitive/tensor/definition.hpp>
#include <cognitive/log/report.hpp>
#include <cognitive/device/cpu/storage.hpp>

namespace cognitive {
    /**
     * @brief Reference to one element of a tensor, returned by `t(i, j, ...)`.
     *
     * Elements live behind the storage lock, so a plain `T&` would escape it.
     * `element_ref` takes the lock on every access instead: reading
     * (`T x = t(0, 1);`) takes the read lock, assigning (`t(0, 1) = x;`) the
     * write lock. It keeps the storage alive.
     *
     * `auto x = t(0, 1);` keeps the *reference*; write `T x = t(0, 1);` (or
     * use `.get()`) to take a copy of the value.
     */
    template<typename T>
    class element_ref {
    public:
        element_ref(const element_ref&) = default;

        /// Current value (read lock).
        T get() const {
            auto access = storage_->request_read();
            return access.data()[position_];
        }

        operator T() const { return get(); }   // NOLINT: implicit on purpose

        /// Stores `value` (write lock). Fails for elements of a const view.
        element_ref& operator=(const T& value) {
            if (read_only_) log::raise<log::code::read_only_write>("operator()");
            auto access = storage_->request_write();
            access.data()[position_] = value;
            return *this;
        }

        element_ref& operator=(const element_ref& other) { return *this = other.get(); }

        friend std::ostream& operator<<(std::ostream& os, const element_ref& ref) {
            return os << ref.get();
        }

    private:
        friend class tensor<T>;

        element_ref(std::shared_ptr<device::cpu::storage<T>> data, std::size_t position, bool read_only)
            : storage_(std::move(data)), position_(position), read_only_(read_only) {}

        std::shared_ptr<device::cpu::storage<T>> storage_;
        std::size_t position_;
        bool read_only_;
    };
}
