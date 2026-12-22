#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <cognitive/log/report.hpp>

/**
 * @file binary.hpp
 * @brief `io::writer` and `io::reader`: little-endian bytes in memory, what a `codec` encodes to and decodes from.
 *
 * Every integer is stored little-endian, whatever the machine, so a file written on one computer reads
 * back on another. A codec only needs these two classes:
 *
 *     static void encode(const point& p, io::writer& out) { out.put<std::uint32_t>(p.x); out.put<std::uint32_t>(p.y); }
 *     static point decode(io::reader& in)                 { return {in.get<std::uint32_t>(), in.get<std::uint32_t>()}; }
 *
 * A `reader` that runs out of bytes reports `io_truncated`, so `decode` never reads past its data.
 */

namespace cognitive::io {
    /// Appends little-endian bytes to a buffer it does not own.
    class writer {
        public:
        explicit writer(std::vector<std::byte>& sink) noexcept : sink_(&sink) {}

        /// Raw bytes, as they are.
        void bytes(const void* data, std::size_t count) {
            const auto* first = static_cast<const std::byte*>(data);
            sink_->insert(sink_->end(), first, first + count);
        }

        /// An unsigned integer of any width, least significant byte first.
        template<std::unsigned_integral U>
        void put(U value) {
            for (std::size_t i = 0; i < sizeof(U); ++i) {
                sink_->push_back(static_cast<std::byte>((static_cast<std::uint64_t>(value) >> (8 * i)) & 0xFFu));
            }
        }

        /// A length (u32) followed by the characters of `text`, no terminator.
        void string(std::string_view text) {
            put<std::uint32_t>(static_cast<std::uint32_t>(text.size()));
            bytes(text.data(), text.size());
        }

        /// Number of bytes in the buffer so far.
        std::size_t size() const noexcept { return sink_->size(); }

        private:
        std::vector<std::byte>* sink_;
    };

    /// Reads little-endian bytes from a buffer it does not own. `source` names it in error messages.
    class reader {
        public:
        explicit reader(std::span<const std::byte> data, std::string_view source = "the data") noexcept
            : data_(data), source_(source) {}

        /// Copies `count` raw bytes into `out`.
        void bytes(void* out, std::size_t count) {
            require(count);
            if (count != 0) std::memcpy(out, data_.data() + position_, count);
            position_ += count;
        }

        /// An unsigned integer of any width, least significant byte first.
        template<std::unsigned_integral U>
        U get() {
            require(sizeof(U));
            std::uint64_t value = 0;
            for (std::size_t i = 0; i < sizeof(U); ++i) {
                value |= static_cast<std::uint64_t>(std::to_integer<std::uint8_t>(data_[position_ + i])) << (8 * i);
            }
            position_ += sizeof(U);
            return static_cast<U>(value);
        }

        /// What `writer::string` wrote.
        std::string string() {
            const std::size_t length = get<std::uint32_t>();
            require(length);
            std::string text(length, '\0');
            bytes(text.data(), length);
            return text;
        }

        /// Bytes not read yet.
        std::size_t remaining() const noexcept { return data_.size() - position_; }
        /// Bytes read so far.
        std::size_t position() const noexcept { return position_; }

        private:
        void require(std::size_t count) const {
            if (count > remaining()) log::raise<log::code::io_truncated>("io::reader", source_, count, remaining());
        }

        std::span<const std::byte> data_;
        std::string source_;
        std::size_t position_ = 0;
    };
}
