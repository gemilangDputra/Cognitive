#pragma once

#include <string_view>

namespace cognitive {
    /// Memory order used when a tensor allocates its own storage.
    enum class layout {
        row_major,     ///< Last dimension is contiguous (C / numpy default).
        column_major   ///< First dimension is contiguous (Fortran / BLAS).
    };

    /// Human readable name of a layout ("row_major" / "column_major").
    constexpr std::string_view to_string(layout value) noexcept {
        return value == layout::row_major ? "row_major" : "column_major";
    }
}
