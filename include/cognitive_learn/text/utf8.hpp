#pragma once

/**
 * @file text/utf8.hpp
 * @brief Reading UTF-8 text one code point at a time.
 *
 * A plain helper with no options: any engine that cuts text into characters can use it.
 * A character is a UTF-8 code point, not a byte, so "é" is one piece. Bytes that are not valid
 * UTF-8 are kept, one piece per byte, so no text is ever lost.
 */

#include <cstddef>
#include <string_view>
#include <vector>

#include <cognitive_learn/module.hpp>

namespace cognitive::learn::text::utf8 {
    /// Bytes of the UTF-8 character that starts at text[at]: 1 for anything that is not valid.
    inline std::size_t code_point_size(std::string_view text, std::size_t at) noexcept {
        const auto lead = static_cast<unsigned char>(text[at]);
        std::size_t size = 1;
        if (lead >= 0xC2 && lead <= 0xDF) size = 2;
        else if (lead >= 0xE0 && lead <= 0xEF) size = 3;
        else if (lead >= 0xF0 && lead <= 0xF4) size = 4;
        if (size == 1 || at + size > text.size()) return 1;

        for (std::size_t k = 1; k < size; ++k) {
            if ((static_cast<unsigned char>(text[at + k]) & 0xC0) != 0x80) return 1;
        }
        return size;
    }

    /// The characters of `text`, as views into it (so `text` must outlive them).
    inline std::vector<std::string_view> code_points(std::string_view text) {
        std::vector<std::string_view> out;
        out.reserve(text.size());
        for (std::size_t at = 0; at < text.size();) {
            const std::size_t size = code_point_size(text, at);
            out.push_back(text.substr(at, size));
            at += size;
        }
        return out;
    }
}
