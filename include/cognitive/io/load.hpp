#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <istream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include <spdlog/fmt/fmt.h>

#include <cognitive/autograd/requires_grad.hpp>
#include <cognitive/geometry/layout.hpp>
#include <cognitive/geometry/text.hpp>
#include <cognitive/geometry/iterate.hpp>
#include <cognitive/io/binary.hpp>
#include <cognitive/io/codec.hpp>
#include <cognitive/io/codec_builtin.hpp>
#include <cognitive/io/cten.hpp>
#include <cognitive/log/report.hpp>
#include <cognitive/tensor/core.hpp>

/**
 * @file load.hpp
 * @brief `cognitive::load<T>`: reads a tensor of element type `T` from a `.cten` file or from a stream.
 *
 *     auto w = cognitive::load<float>("weights");            // reads weights.cten
 *     auto v = cognitive::load<float>("weights.cten");       // the same file
 *     auto g = cognitive::load<float>("weights", cognitive::autograd::requires_grad);
 *     auto c = cognitive::load<float>("weights", cognitive::layout::column_major);
 *     auto s = cognitive::load<int>(stream);                 // any std::istream opened in binary mode
 *
 * `T` must have a `cognitive::io::codec` and must be the type the file was saved with: the name of the
 * type in the file is compared with `codec<T>::name`, and a different one is an error (nothing is
 * converted). To find out what a file holds first, call `cognitive::io::inspect(file)`.
 * The result owns its storage. Its memory layout is `row_major` unless asked otherwise; the values are
 * the same either way. A file that is damaged, cut short, of a newer format version, or not a cten file
 * at all raises `std::runtime_error`; a wrong element type raises `std::invalid_argument`.
 */

namespace cognitive::io {
    /// Reads one record from the current position of `in`. `source` names the stream in error messages.
    template<serializable T>
    tensor<T> read_tensor(std::istream& in, std::string_view source, layout lay, bool requires_grad) {
        constexpr std::string_view where = "load()";
        static_assert(!codec<T>::name.empty(), "codec<T>::name must not be empty");

        const cten_info info = read_cten_header(in, source);
        if (info.dtype != codec<T>::name) log::raise<log::code::io_dtype>(where, source, info.dtype, codec<T>::name);

        const std::size_t count = info.elements();
        const auto data_bytes = static_cast<std::size_t>(info.data_bytes);
        if constexpr (fixed_size_serializable<T>) {
            constexpr std::size_t each = codec<T>::fixed_size;
            const bool fits = each == 0 || count <= std::numeric_limits<std::size_t>::max() / each;
            if (!fits || count * each != data_bytes) {
                log::raise<log::code::io_corrupt>(where, source,
                    fmt::format("{} element(s) of {} take {} byte each, but the data is {} byte(s)", count, codec<T>::name, each, data_bytes));
            }
        }

        // The data, in blocks: a damaged size field ends at the end of the file instead of in a huge allocation.
        std::vector<std::byte> data;
        constexpr std::size_t block = std::size_t{1} << 20;
        for (std::size_t left = data_bytes; left > 0;) {
            const std::size_t take = std::min(left, block);
            const std::size_t at = data.size();
            data.resize(at + take);
            in.read(reinterpret_cast<char*>(data.data() + at), static_cast<std::streamsize>(take));
            const auto got = static_cast<std::size_t>(in.gcount());
            if (got != take) log::raise<log::code::io_truncated>(where, source, left, got);
            left -= take;
        }

        // Decoding writes the elements in logical order, wherever the layout puts them.
        tensor<T> result = tensor<T>::empty(info.shape, lay);
        reader values(data, source);
        if (count != 0) {
            auto access = result.request_write();
            T* out = access.data();
            detail::for_each_offset(result.shape(), [&](std::size_t at) { out[at] = codec<T>::decode(values); },
                                    detail::operand{&result.stride(), result.offset()});
        }
        if (values.remaining() != 0) {
            log::raise<log::code::io_corrupt>(where, source,
                fmt::format("{} byte(s) are left after its {} element(s) of shape {}", values.remaining(), count, shape_text(info.shape)));
        }
        if (requires_grad) result.set_requires_grad(true);
        return result;
    }
}

namespace cognitive {
    /// Reads one tensor from a stream, leaving it after the record (so several can be read in turn).
    template<io::serializable T>
    tensor<T> load(std::istream& in, layout lay = layout::row_major) {
        return io::read_tensor<T>(in, "the stream", lay, false);
    }

    /// The same, and the result requires gradients (a leaf).
    template<io::serializable T>
    tensor<T> load(std::istream& in, autograd::requires_grad_t, layout lay = layout::row_major) {
        return io::read_tensor<T>(in, "the stream", lay, true);
    }

    /// Reads the tensor in `file` (`".cten"` is added unless the name ends with it).
    template<io::serializable T>
    tensor<T> load(const std::filesystem::path& file, layout lay = layout::row_major) {
        const std::filesystem::path path = io::cten_path(file);
        const std::string name = path.string();
        std::ifstream in(path, std::ios::binary);
        if (!in) log::raise<log::code::io_open>("load()", name, "reading");
        tensor<T> result = io::read_tensor<T>(in, name, lay, false);
        if (in.peek() != std::ifstream::traits_type::eof()) {
            log::raise<log::code::io_corrupt>("load()", name, "more data follows the tensor");
        }
        return result;
    }

    /// The same, and the result requires gradients (a leaf).
    template<io::serializable T>
    tensor<T> load(const std::filesystem::path& file, autograd::requires_grad_t, layout lay = layout::row_major) {
        tensor<T> result = load<T>(file, lay);
        result.set_requires_grad(true);
        return result;
    }
}
