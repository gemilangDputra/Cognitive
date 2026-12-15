#pragma once

#include <climits>
#include <cstddef>
#include <limits>
#include <string_view>
#include <type_traits>

#include <cognitive/log/report.hpp>

/**
 * @file checked.hpp
 * @brief `+ - * /`, unary `-`, `abs` and `square` that never invoke undefined behaviour on integers.
 *
 * The built-in operators are undefined for signed integers on overflow (`INT_MAX + 1`, `INT_MIN / -1`,
 * `-INT_MIN`, `abs(INT_MIN)`) and trap (SIGFPE) on a division by zero. The element-wise operations of the
 * library go through these functions instead:
 *
 *  - signed integers (8 to 64 bits, `char` included): a result that does not fit the type is reported as
 *    `log::code::integer_overflow` (throws `std::overflow_error`), a division by zero as
 *    `log::code::integer_div_zero` (throws `std::domain_error`). Nothing is wrapped silently;
 *  - unsigned integers: modular arithmetic, as in C++ (`0u - 1u` is the largest value). It is well defined,
 *    so it is not reported. Narrow unsigned types are computed in `unsigned` so that `uint16 * uint16` cannot
 *    overflow the promoted `int`;
 *  - `bool`: the result is converted back to `bool` as before, only a division by zero is reported;
 *  - every other type (floating point, user-defined numbers): exactly the built-in expression, converted to `T`.
 *
 * Overflow is detected with `__builtin_*_overflow` on GCC and Clang and with portable range checks elsewhere
 * (define `COGNITIVE_NO_OVERFLOW_BUILTINS` to force the portable path).
 */

#if !defined(COGNITIVE_NO_OVERFLOW_BUILTINS) && (defined(__GNUC__) || defined(__clang__))
#    define COGNITIVE_HAS_OVERFLOW_BUILTINS 1
#else
#    define COGNITIVE_HAS_OVERFLOW_BUILTINS 0
#endif

#if defined(__GNUC__) || defined(__clang__)
#    define COGNITIVE_COLD __attribute__((cold, noinline))
#else
#    define COGNITIVE_COLD
#endif

namespace cognitive::checked {
    /// A signed integer type other than `bool`: overflow is an error.
    template<class T>
    inline constexpr bool is_signed_int = std::is_integral_v<T> && std::is_signed_v<T> && !std::is_same_v<T, bool>;
    /// An unsigned integer type other than `bool`: modular arithmetic.
    template<class T>
    inline constexpr bool is_unsigned_int = std::is_integral_v<T> && !std::is_signed_v<T> && !std::is_same_v<T, bool>;
    /// Any integer type other than `bool`.
    template<class T>
    inline constexpr bool is_integer = is_signed_int<T> || is_unsigned_int<T>;

    namespace detail_checked {
        /// Wide enough to print any integer.
        template<class T>
        auto printable(const T& v) {
            if constexpr (std::is_same_v<T, bool>) return static_cast<int>(v);
            else if constexpr (std::is_signed_v<T>) return static_cast<long long>(v);
            else return static_cast<unsigned long long>(v);
        }

        /// The unsigned type that does modular arithmetic for `T` without promoting to a signed `int`.
        template<class T>
        using modular_t = std::common_type_t<std::make_unsigned_t<T>, unsigned>;

        template<class T>
        [[noreturn]] COGNITIVE_COLD void overflow(std::string_view where, const T& x, std::string_view symbol, const T& y) {
            log::raise<log::code::integer_overflow>(where, fmt::format("{} {} {}", printable(x), symbol, printable(y)),
                                                    sizeof(T) * CHAR_BIT);
        }
        template<class T>
        [[noreturn]] COGNITIVE_COLD void overflow_unary(std::string_view where, std::string_view symbol, const T& x) {
            log::raise<log::code::integer_overflow>(where, fmt::format("{}({})", symbol, printable(x)),
                                                    sizeof(T) * CHAR_BIT);
        }
        template<class T>
        [[noreturn]] COGNITIVE_COLD void divide_by_zero(std::string_view where, const T& x) {
            log::raise<log::code::integer_div_zero>(where, printable(x));
        }

        // ---- overflow-detecting primitives: `true` when the exact result does not fit in T -------------------
        template<class T>
        bool add_overflows(T a, T b, T& r) {
#if COGNITIVE_HAS_OVERFLOW_BUILTINS
            return __builtin_add_overflow(a, b, &r);
#else
            constexpr T lo = std::numeric_limits<T>::min(), hi = std::numeric_limits<T>::max();
            if (b > 0 ? a > static_cast<T>(hi - b) : a < static_cast<T>(lo - b)) return true;
            r = static_cast<T>(a + b);
            return false;
#endif
        }
        template<class T>
        bool sub_overflows(T a, T b, T& r) {
#if COGNITIVE_HAS_OVERFLOW_BUILTINS
            return __builtin_sub_overflow(a, b, &r);
#else
            constexpr T lo = std::numeric_limits<T>::min(), hi = std::numeric_limits<T>::max();
            if (b < 0 ? a > static_cast<T>(hi + b) : a < static_cast<T>(lo + b)) return true;
            r = static_cast<T>(a - b);
            return false;
#endif
        }
        template<class T>
        bool mul_overflows(T a, T b, T& r) {
#if COGNITIVE_HAS_OVERFLOW_BUILTINS
            return __builtin_mul_overflow(a, b, &r);
#else
            constexpr T lo = std::numeric_limits<T>::min(), hi = std::numeric_limits<T>::max();
            if (a == 0 || b == 0) { r = 0; return false; }
            if (a > 0) {
                if (b > 0 ? a > static_cast<T>(hi / b) : b < static_cast<T>(lo / a)) return true;
            } else {
                if (b > 0 ? a < static_cast<T>(lo / b) : b < static_cast<T>(hi / a)) return true;
            }
            r = static_cast<T>(a * b);
            return false;
#endif
        }
    }

    inline constexpr std::string_view plus_where = "operator+";
    inline constexpr std::string_view minus_where = "operator-";
    inline constexpr std::string_view times_where = "operator*";
    inline constexpr std::string_view divide_where = "operator/";

    template<class T>
    T add(const T& x, const T& y, std::string_view where = plus_where) {
        if constexpr (is_signed_int<T>) {
            T r{};
            if (detail_checked::add_overflows<T>(x, y, r)) detail_checked::overflow(where, x, "+", y);
            return r;
        } else if constexpr (is_unsigned_int<T>) {
            using U = detail_checked::modular_t<T>;
            return static_cast<T>(static_cast<U>(x) + static_cast<U>(y));
        } else {
            return static_cast<T>(x + y);
        }
    }

    template<class T>
    T sub(const T& x, const T& y, std::string_view where = minus_where) {
        if constexpr (is_signed_int<T>) {
            T r{};
            if (detail_checked::sub_overflows<T>(x, y, r)) detail_checked::overflow(where, x, "-", y);
            return r;
        } else if constexpr (is_unsigned_int<T>) {
            using U = detail_checked::modular_t<T>;
            return static_cast<T>(static_cast<U>(x) - static_cast<U>(y));
        } else {
            return static_cast<T>(x - y);
        }
    }

    template<class T>
    T mul(const T& x, const T& y, std::string_view where = times_where) {
        if constexpr (is_signed_int<T>) {
            T r{};
            if (detail_checked::mul_overflows<T>(x, y, r)) detail_checked::overflow(where, x, "*", y);
            return r;
        } else if constexpr (is_unsigned_int<T>) {
            using U = detail_checked::modular_t<T>;
            return static_cast<T>(static_cast<U>(x) * static_cast<U>(y));
        } else {
            return static_cast<T>(x * y);
        }
    }

    template<class T>
    T div(const T& x, const T& y, std::string_view where = divide_where) {
        if constexpr (std::is_integral_v<T>) {   // bool too: `x / false` traps just like `x / 0`
            if (y == T{}) detail_checked::divide_by_zero(where, x);
            if constexpr (is_signed_int<T>) {
                if (y == static_cast<T>(-1) && x == std::numeric_limits<T>::min()) {
                    detail_checked::overflow(where, x, "/", y);
                }
            }
            return static_cast<T>(x / y);
        } else {
            return static_cast<T>(x / y);
        }
    }

    template<class T>
    T neg(const T& x, std::string_view where = minus_where) {
        if constexpr (is_signed_int<T>) {
            if (x == std::numeric_limits<T>::min()) detail_checked::overflow_unary(where, "-", x);
            return static_cast<T>(-x);
        } else if constexpr (is_unsigned_int<T>) {
            using U = detail_checked::modular_t<T>;
            return static_cast<T>(U{0} - static_cast<U>(x));
        } else {
            return static_cast<T>(-x);
        }
    }
}
