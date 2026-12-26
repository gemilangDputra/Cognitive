#pragma once

#include <functional>
#include <optional>

#include <cognitive/device/cpu/storage.hpp>
#include <cognitive/tensor/declaration.hpp>

namespace cognitive::detail {
    /**
     * @brief Read access to two tensors that may share one storage.
     *
     * A shared storage is locked once (the lock is not recursive). Two
     * different storages are locked in address order, so two threads that
     * combine the same pair in opposite order cannot deadlock.
     */
    template<typename T>
    class paired_read {
    public:
        paired_read(const tensor<T>& a, const tensor<T>& b) {
            if (a.shares_storage_with(b)) {
                first_.emplace(a.request_read());
                a_ = b_ = first_->data();
            } else if (std::less<const void*>{}(a.storage_id(), b.storage_id())) {
                first_.emplace(a.request_read());
                second_.emplace(b.request_read());
                a_ = first_->data();
                b_ = second_->data();
            } else {
                second_.emplace(b.request_read());
                first_.emplace(a.request_read());
                a_ = first_->data();
                b_ = second_->data();
            }
        }

        /// First element of the underlying storage of `a` / `b`.
        const T* a() const noexcept { return a_; }
        const T* b() const noexcept { return b_; }

    private:
        std::optional<device::cpu::read_access<T>> first_;
        std::optional<device::cpu::read_access<T>> second_;
        const T* a_ = nullptr;
        const T* b_ = nullptr;
    };
}
