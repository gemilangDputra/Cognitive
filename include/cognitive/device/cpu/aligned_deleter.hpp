#pragma once

#include <cstddef>

#include <cognitive/device/cpu/allocator.hpp>

namespace cognitive::device::cpu {
    /**
    * @brief Deleter for aligned memory allocations.
    *
    * @tparam T Element type associated with the allocation.
    */
    template<typename T>
    struct aligned_deleter {
        std::size_t alignment;
        void operator()(T* ptr) const noexcept {
            cognitive::device::cpu::deallocate<T>(
                ptr,
                alignment
            );
        }
    };
}