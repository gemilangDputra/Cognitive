#pragma once

#include <concepts>
#include <cstddef>
#include <string_view>

#include <cognitive/io/binary.hpp>

/**
 * @file codec.hpp
 * @brief `io::codec<T>`: the trait that lets a data type be saved to, and loaded from, a file.
 *
 * `save` and `load` only accept a tensor whose element type has a `codec`: the type must say how it
 * encodes itself and how it decodes itself. A type with no codec is rejected at compile time.
 * The numbers and `bool` have one already (`codec_builtin.hpp`); for any other type, specialize it:
 *
 *     template<>
 *     struct cognitive::io::codec<point> {
 *         static constexpr std::string_view name = "point.v1";   // stored in the file, must stay the same
 *         static void encode(const point& value, io::writer& out) { ... }
 *         static point decode(io::reader& in) { ... }
 *         static constexpr std::size_t fixed_size = 8;           // optional: every value is this many bytes
 *     };
 *
 * - `name` identifies the type in the file. `load<T>` refuses a file whose name differs from
 *   `codec<T>::name`, so choose it once and keep it (put a version in it if the encoding may change).
 * - `encode` appends the bytes of one value. `decode` reads them back and returns the value; it must
 *   consume exactly the bytes `encode` wrote. Values may have different sizes (a string, say).
 * - `fixed_size` is optional. When present, `load` checks the size of the data before reading it, which
 *   catches a damaged file early and cheaply.
 *
 * Write integers with `writer::put` / `reader::get` (they are little-endian on every machine).
 */

namespace cognitive::io {
    /// Specialize this for a type to make `tensor<T>` savable and loadable. The primary template is empty on purpose.
    template<class T>
    struct codec {};

    /// `T` can encode itself and decode itself.
    template<class T>
    concept serializable = requires(const T& value, writer& out, reader& in) {
        { codec<T>::name } -> std::convertible_to<std::string_view>;
        { codec<T>::encode(value, out) } -> std::same_as<void>;
        { codec<T>::decode(in) } -> std::same_as<T>;
    };

    /// `T` also says that every value takes the same number of bytes.
    template<class T>
    concept fixed_size_serializable = serializable<T> && requires {
        { codec<T>::fixed_size } -> std::convertible_to<std::size_t>;
    };
}
