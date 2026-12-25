#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <type_traits>

#include <cognitive/log/report.hpp>
#include <cognitive/kernel/native/checked.hpp>
#include <cognitive/properties/is_number_like.hpp>

/**
 * @file sum_accumulator.hpp
 * @brief The running sum behind `sum()` / `mean()`: it accumulates in a wider type than the elements.
 *
 * Adding in the element type itself goes wrong quickly: an `int8_t` sum wraps (or overflows), a `float` sum
 * loses the small terms, a `half` sum overflows to infinity, and `static_cast<T>(count)` for a mean wraps
 * (`int8_t` with 300 elements: 44). So the sum is kept in
 *
 *  - signed integers: a 128-bit integer (64-bit with a check where the compiler has none), exact, so a partial sum
 *    may leave the range of `T` as long as the final sum does not. A final sum outside the range of `T` is
 *    `log::code::integer_overflow` (the result tensor has the element type, it cannot hold it);
 *  - unsigned integers: an unsigned 128-bit integer (64-bit where there is none). The result is the exact sum
 *    reduced modulo 2^bits, the modular arithmetic of the type, and the mean is exact;
 *  - `float`, `double`, `half` (any built-in floating type): `double` (`long double` for `long double`) with
 *    Neumaier compensation, so the rounding error does not grow with the number of elements;
 *  - other fractional types: `long double` with the same compensation (through `static_cast<long double>`);
 *  - anything else (`bool`, strings, ...): the element type itself, as before.
 *
 * `mean_over(n)` divides in the wide type before converting back, so the mean of a million `half` values does
 * not pass through an infinite sum and the mean of integers is exact (truncated toward zero, like `/`).
 *
 * Compensation is an ordinary floating-point technique: it does not survive `-ffast-math`.
 */

namespace cognitive::detail {
#if defined(__SIZEOF_INT128__)
    inline constexpr bool has_int128 = true;
    __extension__ typedef __int128 wide_signed;             // `__extension__`: no -Wpedantic warning
    __extension__ typedef unsigned __int128 wide_unsigned;
#else
    inline constexpr bool has_int128 = false;
    using wide_signed = long long;
    using wide_unsigned = unsigned long long;
#endif

    template<class T>
    struct sum_accumulator {
        static constexpr bool signed_integer = checked::is_signed_int<T>;
        static constexpr bool unsigned_integer = checked::is_unsigned_int<T>;
        static constexpr bool builtin_float = std::is_floating_point_v<T>;
        static constexpr bool other_float = !signed_integer && !unsigned_integer && !builtin_float &&
                                            !std::is_same_v<T, bool> && properties::fractional_number<T>;

        /// The type the running sum is kept in.
        using wide = std::conditional_t<
            signed_integer, wide_signed,
            std::conditional_t<unsigned_integer, wide_unsigned,
                               std::conditional_t<builtin_float,
                                                  std::conditional_t<std::is_same_v<T, long double>, long double, double>,
                                                  std::conditional_t<other_float, long double, T>>>>;

        static constexpr bool compensated = builtin_float || other_float;
        static constexpr bool widened = signed_integer || unsigned_integer || compensated;

        wide acc{};
        wide comp{};   // Neumaier correction (floating types only)

        void add(const T& x) {
            if constexpr (signed_integer) {
                if constexpr (has_int128) acc += static_cast<wide>(x);
                else acc = checked::add<wide>(acc, static_cast<wide>(x), "sum()");
            } else if constexpr (unsigned_integer) {
                acc += static_cast<wide>(x);
            } else if constexpr (compensated) {
                const wide v = static_cast<wide>(x);
                const wide t = acc + v;
                if (std::fabs(acc) >= std::fabs(v)) comp += (acc - t) + v;
                else comp += (v - t) + acc;
                acc = t;
            } else {
                acc = static_cast<T>(acc + x);
            }
        }

        /// The sum, converted to `T`.
        T sum() const {
            if constexpr (signed_integer) {
                return narrow(acc, "sum()");
            } else if constexpr (unsigned_integer) {
                return static_cast<T>(acc);   // modulo 2^bits
            } else if constexpr (compensated) {
                return static_cast<T>(corrected());
            } else {
                return acc;
            }
        }

        /// The sum divided by `n` (in the wide type), converted to `T`.
        T mean_over(std::size_t n) const {
            if constexpr (signed_integer) {
                return n == 0 ? T{} : narrow(acc / static_cast<wide>(n), "mean()");   // |mean| <= max |element|: fits
            } else if constexpr (unsigned_integer) {
                return n == 0 ? T{} : static_cast<T>(acc / static_cast<wide>(n));
            } else if constexpr (compensated) {
                return static_cast<T>(corrected() / static_cast<wide>(n));           // 0 / 0 is nan, like numpy
            } else {
                return static_cast<T>(acc / static_cast<T>(n));
            }
        }

    private:
        /// `acc + comp`, unless that is not finite because the data held a NaN or an infinity (then `acc` says it).
        wide corrected() const {
            const wide r = acc + comp;
            return std::isfinite(r) ? r : acc;
        }

        static T narrow(wide v, const char* where) {
            if (v < static_cast<wide>(std::numeric_limits<T>::min()) || v > static_cast<wide>(std::numeric_limits<T>::max())) {
                log::raise<log::code::integer_overflow>(where, describe(v), sizeof(T) * 8);
            }
            return static_cast<T>(v);
        }

        static std::string describe(wide v) {
            const long long limit = std::numeric_limits<long long>::max();
            if (v > static_cast<wide>(limit) || v < -static_cast<wide>(limit)) return "the sum of the elements";
            return fmt::format("the sum {}", static_cast<long long>(v));
        }
    };
}
