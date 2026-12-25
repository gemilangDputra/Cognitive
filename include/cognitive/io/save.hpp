#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

#include <cognitive/geometry/iterate.hpp>
#include <cognitive/io/binary.hpp>
#include <cognitive/io/codec.hpp>
#include <cognitive/io/codec_builtin.hpp>
#include <cognitive/io/cten.hpp>
#include <cognitive/log/report.hpp>
#include <cognitive/tensor/core.hpp>

/**
 * @file save.hpp
 * @brief `cognitive::save`: writes a tensor to a `.cten` file or to a stream.
 *
 *     cognitive::save(t, "weights");           // writes weights.cten
 *     cognitive::save(t, "weights.cten");      // the same file
 *     cognitive::save(t, stream);              // any std::ostream opened in binary mode
 *
 * The element type needs a `cognitive::io::codec` (see codec.hpp); the numbers and `bool` have one. A
 * type without it does not compile. The file format is described in cten.hpp. Views, slices and
 * column-major tensors are saved by their logical content. An existing file is replaced.
 */

namespace cognitive::io {
    /// Writes one record (header and data) to `os`. `source` names the stream in error messages.
    template<serializable T>
    void write_tensor(std::ostream& os, const tensor<T>& t, std::string_view source = "the stream") {
        static_assert(!codec<T>::name.empty(), "codec<T>::name must not be empty");

        // The data first: its size goes into the header.
        std::vector<std::byte> data;
        if constexpr (fixed_size_serializable<T>) data.reserve(t.size() * codec<T>::fixed_size);
        writer out(data);
        if (t.size() != 0) {
            const auto access = t.request_read();
            const T* elements = access.data();
            detail::for_each_offset(t.shape(), [&](std::size_t at) { codec<T>::encode(elements[at], out); },
                                    detail::operand{&t.stride(), t.offset()});
        }

        cten_info info;
        info.dtype = std::string(codec<T>::name);
        info.shape = t.shape();
        info.data_bytes = data.size();
        write_cten_header(os, info, source);

        os.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
        if (!os) log::raise<log::code::io_write>("save()", source);
    }
}

namespace cognitive {
    /// Writes `t` to a stream, as one record after whatever the stream holds. Open file streams with `std::ios::binary`.
    template<io::serializable T>
    void save(const tensor<T>& t, std::ostream& os) {
        io::write_tensor(os, t);
    }

    /// Writes `t` to the file `file` (`".cten"` is added unless the name ends with it), replacing it.
    template<io::serializable T>
    void save(const tensor<T>& t, const std::filesystem::path& file) {
        const std::filesystem::path path = io::cten_path(file);
        const std::string name = path.string();
        std::ofstream os(path, std::ios::binary | std::ios::trunc);
        if (!os) log::raise<log::code::io_open>("save()", name, "writing");
        io::write_tensor(os, t, name);
        os.close();
        if (!os) log::raise<log::code::io_write>("save()", name);
    }
}
