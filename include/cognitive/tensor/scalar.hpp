#pragma once

#include <cmath>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>

#include <cognitive/log/report.hpp>

/**
 * @file scalar.hpp
 * @brief `scalar_to<T>(s)`: converts the scalar of `tensor op scalar` to the element type, or reports.
 *
 * `static_cast<T>(s)` quietly narrows: `tensor<int> + 2.7` became `+ 2`, `tensor<uint8_t> + (-1)` became `+ 255`,
 * and a `double` that does not fit a `float` or an `int` is undefined behaviour. `scalar_to` converts only when
 * the *value* survives, and otherwise reports `log::code::scalar_not_representable` (throws
 * `std::invalid_argument`):
 *
 *  - integer to integer: the value must lie in the range of the element type (a negative number is never an
 *    unsigned value);
 *  - floating point to integer: finite, with no fractional part (`2.0` is fine, `2.7` is not), and in range;
 *  - integer to floating point: always finite, so allowed; a large integer may be rounded to the nearest
 *    floating value (`std::int64_t` to `float`), the way every mixed-type expression does;
 *  - floating point to floating point: NaN and infinity pass through, a finite value must not be larger than
 *    the largest finite value of the element type (it would become infinity); ordinary rounding
 *    (`0.1` to `float`) is accepted;
 *  - any other type (user-defined numbers, strings, ...): `static_cast<T>(s)`, as before.
 */

namespace cognitive::detail {
    namespace scalar_detail {
        template<class T>
        auto printable(const T& v) {
            if constexpr (std::is_same_v<T, bool>) return static_cast<int>(v);
            else if constexpr (std::is_integral_v<T> && std::is_signed_v<T>) return static_cast<long long>(v);
            else if constexpr (std::is_integral_v<T>) return static_cast<unsigned long long>(v);
            else return v;
        }

        /// `v` (an integer of type From) lies in the range of the integer type `To`.
        template<class To, class From>
        constexpr bool integer_fits(From v) noexcept {
            if constexpr (std::is_same_v<To, bool>) {
                return v == From{} || v == static_cast<From>(1);
            } else if constexpr (std::is_same_v<From, bool>) {
                return true;   // 0 or 1 fits every other integer type
            } else if constexpr (std::is_signed_v<From> && std::is_signed_v<To>) {
                using W = std::common_type_t<From, To>;
                return static_cast<W>(v) >= static_cast<W>(std::numeric_limits<To>::min()) &&
                       static_cast<W>(v) <= static_cast<W>(std::numeric_limits<To>::max());
            } else if constexpr (!std::is_signed_v<From> && !std::is_signed_v<To>) {
                using W = std::common_type_t<From, To>;
                return static_cast<W>(v) <= static_cast<W>(std::numeric_limits<To>::max());
            } else if constexpr (std::is_signed_v<From>) {   // signed value, unsigned target
                using W = std::common_type_t<std::make_unsigned_t<From>, To>;
                return v >= From{} && static_cast<W>(v) <= static_cast<W>(std::numeric_limits<To>::max());
            } else {                                          // unsigned value, signed target
                using W = std::common_type_t<From, std::make_unsigned_t<To>>;
                return static_cast<W>(v) <= static_cast<W>(std::numeric_limits<To>::max());
            }
        }

        /// `v` is an integral value inside the range of the integer type `To`.
        template<class To>
        bool whole_value_fits(long double v) noexcept {
            if constexpr (std::is_same_v<To, bool>) {
                return v == 0.0L || v == 1.0L;
            } else {
                // Powers of two are exact in long double, so the bounds are exact: [-2^digits, 2^digits) or [0, 2^digits).
                constexpr int digits = std::numeric_limits<To>::digits;
                const long double upper = std::ldexp(1.0L, digits);
                const long double lower = std::is_signed_v<To> ? -upper : 0.0L;
                return v >= lower && v < upper;
            }
        }

        template<class To>
        std::string integer_range_text() {
            if constexpr (std::is_same_v<To, bool>) {
                return "[0, 1]";
            } else {
                return fmt::format("[{}, {}]", printable(std::numeric_limits<To>::min()),
                                   printable(std::numeric_limits<To>::max()));
            }
        }

        [[noreturn]] inline void reject(std::string_view where, const std::string& reason) {
            log::raise<log::code::scalar_not_representable>(where, reason);
        }
    }

    /// `s` as an element of type `To`, or an error when the value would change (see the file comment).
    template<class To, class From>
    To scalar_to(const From& s, std::string_view where) {
        using namespace scalar_detail;
        if constexpr (std::is_same_v<To, From>) {
            return s;
        } else if constexpr (std::is_integral_v<To> && std::is_integral_v<From>) {
            if (!integer_fits<To>(s)) {
                reject(where, fmt::format("{} is outside the range {} of the element type", printable(s),
                                          integer_range_text<To>()));
            }
            return static_cast<To>(s);
        } else if constexpr (std::is_integral_v<To> && std::is_floating_point_v<From>) {
            const long double v = static_cast<long double>(s);
            if (std::isnan(v) || std::isinf(v)) {
                reject(where, fmt::format("{} cannot be converted to an integer element type", v));
            }
            if (v != std::trunc(v)) {
                reject(where, fmt::format("{} has a fractional part and the element type is an integer type", s));
            }
            if (!whole_value_fits<To>(v)) {
                reject(where, fmt::format("{} is outside the range {} of the element type", s, integer_range_text<To>()));
            }
            return static_cast<To>(s);
        } else if constexpr (std::is_floating_point_v<To> && (std::is_integral_v<From> || std::is_floating_point_v<From>)) {
            if constexpr (std::numeric_limits<To>::is_specialized) {
                const long double v = static_cast<long double>(s);
                const long double largest = static_cast<long double>(std::numeric_limits<To>::max());
                if (std::isfinite(v) && (v > largest || v < -largest)) {
                    reject(where, fmt::format("{} is larger than the largest finite value of the element type ({})",
                                              printable(s), std::numeric_limits<To>::max()));
                }
            }
            return static_cast<To>(s);
        } else {
            return static_cast<To>(s);   // user-defined numbers and other types keep their own conversion
        }
    }
}
