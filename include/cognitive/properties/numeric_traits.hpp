#pragma once

#include <concepts>
#include <limits>

#include <cognitive/properties/is_can_binary.hpp>
#include <cognitive/properties/is_can_compare.hpp>

/**
 * @file numeric_traits.hpp
 * @brief `numeric_traits<T>`: the two facts about an element type that the library cannot read from
 *        its operators: "can it hold a NaN?" and "what is its machine epsilon?".
 *
 * `std::numeric_limits<T>` answers both for the built-in types, but a user-defined number (fixed-point,
 * dual number, a wrapper around `float`) usually leaves `numeric_limits` unspecialized, and then
 * `has_quiet_NaN` is `false` and `epsilon()` is `T()` (zero): NaN stops propagating and tolerances
 * become 0, silently. This header closes that gap by asking the type, not `numeric_limits`:
 *
 *   - `is_nan(x)`: for a type with a `numeric_limits` specialization it follows `has_quiet_NaN`; for any
 *     other type that can be compared with `==` it asks the type itself (`!(x == x)`, true only for a
 *     NaN); a type with no `==` never holds a NaN.
 *   - `epsilon<T>()`: `numeric_limits<T>::epsilon()` when specialized; otherwise it is measured with
 *     `+`, `*`, `/` and `==` (the smallest power of 1/2 that still changes `1 + e`).
 *
 * To state the facts directly, specialize the trait and override only what differs:
 *
 *     template<>
 *     struct cognitive::properties::numeric_traits<fixed16>
 *         : cognitive::properties::default_numeric_traits<fixed16> {
 *         static fixed16 epsilon() { return fixed16::from_raw(1); }
 *     };
 */

namespace cognitive::properties {
    namespace detail_traits {
        template<class T>
        inline constexpr bool always_false = false;
    }

    /// What the library assumes when `numeric_traits<T>` is not specialized.
    template<class T>
    struct default_numeric_traits {
        /// `is_nan` can return `true` for this type.
        static constexpr bool may_be_nan = std::numeric_limits<T>::is_specialized
                                               ? std::numeric_limits<T>::has_quiet_NaN
                                               : can_equal<T>;

        /// `x` is a NaN: `false` for every type that cannot hold one.
        static constexpr bool is_nan(const T& x) {
            if constexpr (may_be_nan) {
                return !(x == x);
            } else {
                (void)x;
                return false;
            }
        }

        /// Distance from `1` to the next larger value of `T`.
        static constexpr T epsilon() {
            if constexpr (std::numeric_limits<T>::is_specialized) {
                return std::numeric_limits<T>::epsilon();
            } else if constexpr (can_add<T> && can_mul<T> && can_div<T> && can_equal<T> && requires { T{1}; }) {
                const T one{1};
                const T half = static_cast<T>(one / static_cast<T>(one + one));
                T eps = one;
                for (int i = 0; i < 4096; ++i) {
                    const T next = static_cast<T>(eps * half);
                    if (static_cast<T>(one + next) == one) break;
                    eps = next;
                }
                return eps;
            } else {
                static_assert(detail_traits::always_false<T>,
                              "cannot find the epsilon of this type: specialize "
                              "cognitive::properties::numeric_traits<T>::epsilon()");
                return T{};
            }
        }
    };

    /// Customization point; specialize it (deriving from `default_numeric_traits<T>`) to override a fact.
    template<class T>
    struct numeric_traits : default_numeric_traits<T> {};

    /// `x` is a NaN. Always `false`, and free at run time, for a type that cannot hold one.
    template<class T>
    constexpr bool is_nan(const T& x) {
        return numeric_traits<T>::is_nan(x);
    }

    /// Machine epsilon of `T` (see the file comment).
    template<class T>
    constexpr T epsilon() {
        return numeric_traits<T>::epsilon();
    }
}
