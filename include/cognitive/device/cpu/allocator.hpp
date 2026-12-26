#pragma once

#include <new>
#include <cstddef>

namespace cognitive::device::cpu {
    /**
     * @brief Allocates an aligned block of raw memory for elements of type T.
     *
     * @tparam T Element type associated with the allocation.
     * @param count Number of elements to allocate.
     * @param alignment Alignment requirement in bytes.
     * @return Pointer to the allocated memory.
     */
    template<typename T>
    T* allocate(
        std::size_t count,
        std::size_t alignment
    ) {
        return static_cast<T*>(
            ::operator new[](
                sizeof(T) * count,
                std::align_val_t{alignment}
            )
        );
    }

    /**
     * @brief Releases a previously allocated aligned memory block.
     *
     * @tparam T Element type associated with the allocation.
     * @param ptr Pointer to the memory block.
     * @param alignment Alignment used during allocation.
     */
    template<typename T>
    void deallocate(
        T* ptr,
        std::size_t alignment
    ) noexcept {
        if (!ptr) return;

        ::operator delete[](
            ptr,
            std::align_val_t{alignment}
        );
    }
}