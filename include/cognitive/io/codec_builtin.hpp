#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>
#include <type_traits>

#include <cognitive/io/codec.hpp>

/**
 * @file codec_builtin.hpp
 * @brief The codecs of `bool`, the integers and `float` / `double`.
 *
 * | Type | Name | Bytes |
 * |---|---|---|
 * | `bool` | `bool` | 1 (0 or 1) |
 * | signed integers | `int8` `int16` `int32` `int64` | 1 / 2 / 4 / 8, two's complement |
 * | unsigned integers | `uint8` `uint16` `uint32` `uint64` | 1 / 2 / 4 / 8 |
 * | `float`, `double` | `float32`, `float64` | 4 / 8, IEEE 754 bits |
 *
 * All little-endian. The name depends on the size and the signedness, not on the C++ spelling, so `long`
 * and `long long` (both 64 bits on most machines) read each other's files. A `long double` that is not
 * IEEE 754 binary64 (the 80-bit one of x86 Linux) has no codec: its bytes differ between compilers.
 */

namespace cognitive::io {
    template<>
    struct codec<bool> {
        static constexpr std::string_view name = "bool";
        static constexpr std::size_t fixed_size = 1;
        static void encode(bool value, writer& out) { out.put<std::uint8_t>(value ? 1 : 0); }
        static bool decode(reader& in) { return in.get<std::uint8_t>() != 0; }
    };

    template<class T>
        requires (std::is_integral_v<T> && !std::is_same_v<T, bool> && (sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 || sizeof(T) == 8))
    struct codec<T> {
        using unsigned_type = std::make_unsigned_t<T>;
        static constexpr std::size_t fixed_size = sizeof(T);
        static constexpr std::string_view name = [] {
            if constexpr (std::is_signed_v<T>) {
                if constexpr (sizeof(T) == 1) return std::string_view("int8");
                else if constexpr (sizeof(T) == 2) return std::string_view("int16");
                else if constexpr (sizeof(T) == 4) return std::string_view("int32");
                else return std::string_view("int64");
            } else {
                if constexpr (sizeof(T) == 1) return std::string_view("uint8");
                else if constexpr (sizeof(T) == 2) return std::string_view("uint16");
                else if constexpr (sizeof(T) == 4) return std::string_view("uint32");
                else return std::string_view("uint64");
            }
        }();

        static void encode(T value, writer& out) { out.put<unsigned_type>(static_cast<unsigned_type>(value)); }
        static T decode(reader& in) { return static_cast<T>(in.get<unsigned_type>()); }
    };

    template<class T>
        requires (std::is_floating_point_v<T> && std::numeric_limits<T>::is_iec559 && (sizeof(T) == 4 || sizeof(T) == 8))
    struct codec<T> {
        using bits_type = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
        static constexpr std::size_t fixed_size = sizeof(T);
        static constexpr std::string_view name = sizeof(T) == 4 ? std::string_view("float32") : std::string_view("float64");

        static void encode(T value, writer& out) { out.put<bits_type>(std::bit_cast<bits_type>(value)); }
        static T decode(reader& in) { return std::bit_cast<T>(in.get<bits_type>()); }
    };
}
