#pragma once

#include <cstddef>
#include <type_traits>

#include <cognitive/geometry/slice.hpp>
#include <cognitive/properties/is_can_cast.hpp>
#include <cognitive/properties/is_number_like.hpp>
#include <cognitive/geometry/views.hpp>

namespace cognitive::detail {
    /// An integer index (bool excluded): anything that behaves like a whole number.
    template<class X>
    concept integer_index = properties::whole_number<std::remove_cvref_t<X>> &&
                            properties::can_cast<std::remove_cvref_t<X>, std::ptrdiff_t> &&
                            !std::is_same_v<std::remove_cvref_t<X>, bool>;

    template<class X>
    concept slice_index = std::is_same_v<std::remove_cvref_t<X>, cognitive::slice>;

    /// Valid argument of `t(...)`: an integer or a `slice`.
    template<class X>
    concept index_like = integer_index<X> || slice_index<X>;

    template<index_like X>
    constexpr shape::index_spec to_spec(const X& x) noexcept {
        if constexpr (slice_index<X>) return {true, 0, x};
        else return {false, static_cast<std::ptrdiff_t>(x), {}};
    }
}
