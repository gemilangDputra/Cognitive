#pragma once

#include <cstddef>

#include <cognitive/memory/allocator.hpp>

namespace cognitive::memory {
    /**
    * @brief Deleter for aligned memory allocations.
    *
    * @tparam T Element type associated with the allocation.
    */
    template<typename T>
    struct aligned_deleter {
        std::size_t alignment;
        void operator()(T* ptr) const noexcept {
            cognitive::memory::deallocate<T>(
                ptr,
                alignment
            );
        }
    };
}