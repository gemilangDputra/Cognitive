#pragma once

/**
 * @file optimizer/copt.hpp
 * @brief The `.copt` file format: the saved state of an optimizer, and how to read its header.
 *
 * A `.copt` file is made like a `.cten` file (`cognitive/io/cten.hpp`), with a magic number first, then
 * metadata, then data, but it holds an optimizer instead of one tensor. Besides tensors it says
 * *which* optimizer it belongs to and with which hyperparameters. All integers are little-endian.
 *
 *     offset  size      field
 *     0       4         magic number: 43 4F 50 54  ("COPT")
 *     4       2         format version (u16), 1 today
 *     6       2         flags (u16), 0 in version 1
 *     8       4 + n     optimizer name ("sgd", "adam", "rmsprop"): length (u32) and characters
 *     ..      4 + n     element type name of the state tensors ("float32"): length and characters
 *     ..      4         number of hyperparameters (u32)
 *     ..      *         each hyperparameter: name (length and characters), value (u64, the bits of a float64)
 *     ..      4         number of parameters (u32)
 *     ..      *         the state of each parameter, in the order they were added (see below)
 *
 * The state of one parameter:
 *
 *     4         number of state tensors, the "slots" (u32)
 *     *         each slot: name (length and characters), then one complete `.cten` record
 *
 * What the slots are depends on the optimizer: `sgd` with momentum has `velocity`, `adam` has `m`, `v`,
 * `b1_pow` and `b2_pow`, `rmsprop` has `square_avg`. Plain `sgd` has none. Hyperparameters are written
 * as float64 whatever the element type, which is exact for `float` and `double`.
 *
 * The parameters themselves are not in the file: they belong to the model. The state is matched to the
 * parameters by position, so load it into an optimizer that has the same parameters added in the same order.
 */

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <istream>
#include <ostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <spdlog/fmt/fmt.h>

#include <cognitive/io/binary.hpp>
#include <cognitive/io/cten.hpp>
#include <cognitive/log/report.hpp>

namespace cognitive::learn::optimizer {
    /// The first four bytes of every file: "COPT".
    inline constexpr std::array<std::uint8_t, 4> copt_magic{0x43, 0x4F, 0x50, 0x54};
    /// The format version this library writes, and the newest one it reads.
    inline constexpr std::uint16_t copt_version = 1;
    /// File name extension, with the dot.
    inline constexpr std::string_view copt_extension = ".copt";
    /// The longest name (optimizer, element type, hyperparameter, slot) accepted.
    inline constexpr std::size_t copt_max_name = 4096;
    /// The most hyperparameters, and the most slots per parameter, accepted.
    inline constexpr std::size_t copt_max_fields = 256;

    /// One hyperparameter by name, as it is stored.
    struct hyperparameter {
        std::string name;
        double value = 0.0;
    };

    /// What the header of a file says, without reading the state.
    struct copt_info {
        std::uint16_t version = copt_version;
        std::string optimizer;                           ///< "sgd", "adam", "rmsprop"
        std::string dtype;                               ///< element type of the state tensors, `codec<T>::name`
        std::vector<hyperparameter> hyperparameters;     ///< learning_rate, momentum, ...
        std::size_t parameters = 0;                      ///< how many parameters the state is for

        /// The value of the hyperparameter `name`, or `fallback` when the file has none.
        double value_of(std::string_view name, double fallback = 0.0) const {
            for (const hyperparameter& h : hyperparameters) {
                if (h.name == name) return h.value;
            }
            return fallback;
        }
    };

    /// The file a name refers to: `".copt"` is added unless the name already ends with it.
    inline std::filesystem::path copt_path(std::filesystem::path file) {
        if (file.extension() != copt_extension) file += copt_extension;
        return file;
    }

    /// Writes what `fill(writer&)` appends to `os`. For the small pieces between records.
    template<class Fill>
    void write_piece(std::ostream& os, std::string_view source, Fill&& fill) {
        std::vector<std::byte> bytes;
        io::writer out(bytes);
        fill(out);
        os.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (!os) log::raise<log::code::io_write>("optimizer::save()", source);
    }

    /// Writes the header of a `.copt` file.
    inline void write_copt_header(std::ostream& os, const copt_info& info, std::string_view source) {
        const auto check_name = [&](std::string_view text, std::string_view what) {
            if (text.empty() || text.size() > copt_max_name) {
                log::raise<log::code::io_corrupt>("optimizer::save()", source,
                                                  fmt::format("{} has {} characters (1 to {} are allowed)", what, text.size(), copt_max_name));
            }
        };
        check_name(info.optimizer, "the optimizer name");
        check_name(info.dtype, "the element type name");
        if (info.hyperparameters.size() > copt_max_fields) {
            log::raise<log::code::io_corrupt>("optimizer::save()", source,
                                              fmt::format("{} hyperparameters are more than the {} a file can hold", info.hyperparameters.size(), copt_max_fields));
        }
        for (const hyperparameter& h : info.hyperparameters) check_name(h.name, "a hyperparameter name");

        write_piece(os, source, [&](io::writer& out) {
            for (std::uint8_t b : copt_magic) out.put<std::uint8_t>(b);
            out.put<std::uint16_t>(copt_version);
            out.put<std::uint16_t>(0);                                           // flags
            out.string(info.optimizer);
            out.string(info.dtype);
            out.put<std::uint32_t>(static_cast<std::uint32_t>(info.hyperparameters.size()));
            for (const hyperparameter& h : info.hyperparameters) {
                out.string(h.name);
                out.put<std::uint64_t>(std::bit_cast<std::uint64_t>(h.value));
            }
            out.put<std::uint32_t>(static_cast<std::uint32_t>(info.parameters));
        });
    }

    /// Reads and checks the header at the current position of `in`. `source` names the stream in errors.
    inline copt_info read_copt_header(std::istream& in, std::string_view source) {
        constexpr std::string_view where = "optimizer::load()";
        io::read_magic(in, copt_magic, "copt", source);

        copt_info info;
        info.version = io::read_uint<std::uint16_t>(in, source);
        if (info.version == 0 || info.version > copt_version) {
            log::raise<log::code::io_version>(where, source, info.version, copt_version);
        }
        const auto flags = io::read_uint<std::uint16_t>(in, source);
        if (flags != 0) {
            log::raise<log::code::io_corrupt>(where, source, fmt::format("it sets flags 0x{:04X}, which version {} does not define", flags, info.version));
        }

        info.optimizer = io::read_string(in, source, copt_max_name, "the optimizer name");
        info.dtype = io::read_string(in, source, copt_max_name, "the element type name");
        if (info.optimizer.empty() || info.dtype.empty()) {
            log::raise<log::code::io_corrupt>(where, source, "the optimizer name or the element type name is empty");
        }

        const std::size_t fields = io::read_uint<std::uint32_t>(in, source);
        if (fields > copt_max_fields) {
            log::raise<log::code::io_corrupt>(where, source, fmt::format("it claims {} hyperparameters, more than the {} a file can hold", fields, copt_max_fields));
        }
        info.hyperparameters.reserve(fields);
        for (std::size_t i = 0; i < fields; ++i) {
            hyperparameter h;
            h.name = io::read_string(in, source, copt_max_name, "a hyperparameter name");
            h.value = std::bit_cast<double>(io::read_uint<std::uint64_t>(in, source));
            for (const hyperparameter& seen : info.hyperparameters) {
                if (seen.name == h.name) log::raise<log::code::io_corrupt>(where, source, fmt::format("the hyperparameter '{}' appears twice", h.name));
            }
            info.hyperparameters.push_back(std::move(h));
        }

        info.parameters = io::read_uint<std::uint32_t>(in, source);
        return info;
    }

    /// Reads only the header of a file: optimizer, element type, hyperparameters, number of parameters. `".copt"` is added as in `load`.
    inline copt_info inspect_copt(const std::filesystem::path& file) {
        const std::filesystem::path path = copt_path(file);
        std::ifstream in(path, std::ios::binary);
        if (!in) log::raise<log::code::io_open>("optimizer::inspect()", path.string(), "reading");
        return read_copt_header(in, path.string());
    }
}
