#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <istream>
#include <limits>
#include <ostream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <spdlog/fmt/fmt.h>

#include <cognitive/tensor/definition.hpp>
#include <cognitive/io/binary.hpp>
#include <cognitive/log/report.hpp>

/**
 * @file cten.hpp
 * @brief The `.cten` file format: what a saved tensor looks like on disk, and how to read its header.
 *
 * All integers are little-endian. A file is one record:
 *
 *     offset  size      field
 *     0       4         magic number: 43 54 45 4E  ("CTEN")
 *     4       2         format version (u16), 1 today
 *     6       2         flags (u16), 0 in version 1
 *     8       4 + n     element type name: length n (u32), then n characters (UTF-8, no terminator)
 *     ..      4         rank (u32)
 *     ..      8 * rank  shape, one u64 per dimension
 *     ..      8         size of the data in bytes (u64)
 *     ..      *         the data: every element, flat, in row-major (logical) order,
 *                       each written by the `codec` of its type
 *
 * The data is always in logical order, so a transposed view, a slice and a column-major tensor all
 * save the same way, and a file does not remember how the tensor was laid out in memory. Gradient
 * state (`requires_grad`, `grad`) is not saved.
 *
 * Records follow each other, so several tensors can be written to one stream one after the other and
 * read back in the same order.
 */

namespace cognitive::io {
    /// The first four bytes of every file: "CTEN".
    inline constexpr std::array<std::uint8_t, 4> cten_magic{0x43, 0x54, 0x45, 0x4E};
    /// The format version this library writes, and the newest one it reads.
    inline constexpr std::uint16_t cten_version = 1;
    /// File name extension, with the dot.
    inline constexpr std::string_view cten_extension = ".cten";
    /// A tensor with more dimensions than this is neither saved nor loaded.
    inline constexpr std::size_t cten_max_rank = 256;
    /// The longest element type name accepted.
    inline constexpr std::size_t cten_max_name = 4096;

    /// What the header of a file says, without reading the data.
    struct cten_info {
        std::uint16_t version = cten_version;
        std::string dtype;                 ///< `codec<T>::name` of the element type
        shape_t shape;
        std::uint64_t data_bytes = 0;      ///< size of the data that follows the header

        /// Product of the shape (an empty shape, a scalar, has one element).
        std::size_t elements() const {
            std::size_t count = 1;
            for (std::size_t extent : shape) count *= extent;
            return count;
        }
    };

    /// The file a name refers to: `".cten"` is added unless the name already ends with it.
    /// `"weights"` and `"weights.cten"` are the same file; `"run.1"` is `"run.1.cten"`.
    inline std::filesystem::path cten_path(std::filesystem::path file) {
        if (file.extension() != cten_extension) file += cten_extension;
        return file;
    }

    /// Reads exactly `count` bytes from `in`, or reports that the source ends too early (`io_truncated`).
    inline void read_exact(std::istream& in, void* out, std::size_t count, std::string_view source) {
        in.read(static_cast<char*>(out), static_cast<std::streamsize>(count));
        const auto got = static_cast<std::size_t>(in.gcount());
        if (got != count) log::raise<log::code::io_truncated>("io::read_exact()", source, count, got);
    }

    /// Reads one little-endian unsigned integer from `in`.
    template<std::unsigned_integral U>
    U read_uint(std::istream& in, std::string_view source) {
        std::array<std::byte, sizeof(U)> raw;
        read_exact(in, raw.data(), raw.size(), source);
        reader r(raw, source);
        return r.get<U>();
    }

    /// Reads what `writer::string` wrote: a length (u32) and the characters. At most `max_length` characters are accepted.
    inline std::string read_string(std::istream& in, std::string_view source, std::size_t max_length, std::string_view what) {
        const std::size_t length = read_uint<std::uint32_t>(in, source);
        if (length > max_length) {
            log::raise<log::code::io_corrupt>("io::read_string()", source,
                                              fmt::format("{} has {} characters, more than the {} allowed", what, length, max_length));
        }
        std::string text(length, '\0');
        read_exact(in, text.data(), length, source);
        return text;
    }

    /// "43 54 45 4E": bytes as hexadecimal pairs.
    inline std::string hex_bytes(const std::byte* data, std::size_t count) {
        std::string text;
        for (std::size_t i = 0; i < count; ++i) {
            if (i > 0) text += ' ';
            text += fmt::format("{:02X}", std::to_integer<unsigned>(data[i]));
        }
        return text.empty() ? std::string("(nothing)") : text;
    }

    /// Checks the first four bytes of `in` against `expected`. `format` ("cten", "copt") names the kind of file in the error.
    inline void read_magic(std::istream& in, const std::array<std::uint8_t, 4>& expected, std::string_view format, std::string_view source) {
        constexpr std::string_view where = "io::read_magic()";
        std::array<std::byte, 4> magic{};
        in.read(reinterpret_cast<char*>(magic.data()), static_cast<std::streamsize>(magic.size()));
        const auto got = static_cast<std::size_t>(in.gcount());
        std::array<std::byte, 4> wanted{};
        for (std::size_t i = 0; i < 4; ++i) wanted[i] = static_cast<std::byte>(expected[i]);
        const std::string wanted_text = hex_bytes(wanted.data(), 4);
        if (got < magic.size()) {
            if (got == 0) log::raise<log::code::io_truncated>(where, source, magic.size(), got);
            log::raise<log::code::io_magic>(where, source, format, hex_bytes(magic.data(), got), wanted_text);
        }
        for (std::size_t i = 0; i < magic.size(); ++i) {
            if (std::to_integer<std::uint8_t>(magic[i]) != expected[i]) {
                log::raise<log::code::io_magic>(where, source, format, hex_bytes(magic.data(), magic.size()), wanted_text);
            }
        }
    }

    /// Writes the header of a record whose data is `info.data_bytes` bytes long.
    inline void write_cten_header(std::ostream& os, const cten_info& info, std::string_view source) {
        if (info.shape.size() > cten_max_rank) {
            log::raise<log::code::io_corrupt>("io::write_header()", source,
                                              fmt::format("a tensor with {} dimensions is more than the {} a file can hold",
                                                          info.shape.size(), cten_max_rank));
        }
        if (info.dtype.empty() || info.dtype.size() > cten_max_name) {
            log::raise<log::code::io_corrupt>("io::write_header()", source,
                                              fmt::format("the element type name has {} characters (1 to {} are allowed)",
                                                          info.dtype.size(), cten_max_name));
        }

        std::vector<std::byte> bytes;
        writer out(bytes);
        for (std::uint8_t b : cten_magic) out.put<std::uint8_t>(b);
        out.put<std::uint16_t>(cten_version);
        out.put<std::uint16_t>(0);                       // flags
        out.string(info.dtype);
        out.put<std::uint32_t>(static_cast<std::uint32_t>(info.shape.size()));
        for (std::size_t extent : info.shape) out.put<std::uint64_t>(static_cast<std::uint64_t>(extent));
        out.put<std::uint64_t>(info.data_bytes);

        os.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (!os) log::raise<log::code::io_write>("io::write_header()", source);
    }

    /// Reads and checks the header at the current position of `in`. `source` names the stream in errors.
    inline cten_info read_cten_header(std::istream& in, std::string_view source) {
        constexpr std::string_view where = "io::read_header()";

        read_magic(in, cten_magic, "cten", source);

        cten_info info;
        info.version = read_uint<std::uint16_t>(in, source);
        if (info.version == 0 || info.version > cten_version) {
            log::raise<log::code::io_version>(where, source, info.version, cten_version);
        }
        const auto flags = read_uint<std::uint16_t>(in, source);
        if (flags != 0) {
            log::raise<log::code::io_corrupt>(where, source, fmt::format("it sets flags 0x{:04X}, which version {} does not define", flags, info.version));
        }

        // the element type
        const std::size_t name_length = read_uint<std::uint32_t>(in, source);
        if (name_length == 0 || name_length > cten_max_name) {
            log::raise<log::code::io_corrupt>(where, source, fmt::format("the element type name has {} characters (1 to {} are allowed)", name_length, cten_max_name));
        }
        info.dtype.resize(name_length);
        read_exact(in, info.dtype.data(), name_length, source);

        // the shape
        const std::size_t rank = read_uint<std::uint32_t>(in, source);
        if (rank > cten_max_rank) {
            log::raise<log::code::io_corrupt>(where, source, fmt::format("it claims {} dimensions, more than the {} a file can hold", rank, cten_max_rank));
        }
        info.shape.reserve(rank);
        std::size_t elements = 1;
        for (std::size_t d = 0; d < rank; ++d) {
            const std::uint64_t extent = read_uint<std::uint64_t>(in, source);
            if (extent > std::numeric_limits<std::size_t>::max()) {
                log::raise<log::code::io_corrupt>(where, source, fmt::format("dimension {} has {} elements, too many for this machine", d, extent));
            }
            info.shape.push_back(static_cast<std::size_t>(extent));
            if (extent == 0) {
                elements = 0;
            } else if (elements != 0 && elements > std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(extent)) {
                log::raise<log::code::io_corrupt>(where, source, "its shape has more elements than this machine can count");
            } else {
                elements *= static_cast<std::size_t>(extent);
            }
        }

        info.data_bytes = read_uint<std::uint64_t>(in, source);
        if (info.data_bytes > std::numeric_limits<std::size_t>::max()) {
            log::raise<log::code::io_corrupt>(where, source, fmt::format("its data of {} bytes is too large for this machine", info.data_bytes));
        }
        return info;
    }

    /// Reads only the header of a file (element type, shape, size), not the data. `".cten"` is added to the name as in `load`.
    inline cten_info inspect(const std::filesystem::path& file) {
        const std::filesystem::path path = cten_path(file);
        std::ifstream in(path, std::ios::binary);
        if (!in) log::raise<log::code::io_open>("io::inspect()", path.string(), "reading");
        return read_cten_header(in, path.string());
    }
}
