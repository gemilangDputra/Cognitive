#pragma once

/**
 * @file text/engine/default_engine.hpp
 * @brief The basic engine: cuts text into characters or words and keeps a `vocabulary`.
 *
 *     default_engine eng;                                         // characters
 *     default_engine words({.by = default_engine::unit::word});   // words, cut at space, tab, \r, \n
 *
 *     eng.fit("hello");          // learns h e l o, in the order they first appear
 *     eng.encode("hello");       // tensor<int64>: ids of h e l l o
 *     eng.decode(ids);           // "hello"
 *
 * How text is cut is the engine's own business, so its options live here
 * (`default_engine_options`) and nowhere else: the tokenizer and the vocabulary never see them.
 *
 *     opt.by = word;                 // by words, cut at the delimiters
 *     "a cat, a dog"                 // "a" "cat," "a" "dog"   (delimiters: space, tab, \r, \n)
 *
 *     opt.n = 2; opt.joiner = "_";   // bigrams: n pieces side by side, one step at a time
 *     "a b c"                        // "a_b" "b_c"
 *
 * A character is a UTF-8 code point (text/utf8.hpp), so "é" is one token.
 *
 * Decoding is exact for characters. For words it cannot be: the delimiters are not tokens, so the
 * words are put back with `word_separator` between them ("a  b" comes back as "a b"). With n > 1
 * the joiner must appear only between the pieces of a gram, never inside a piece.
 *
 * The vocabulary (text/vocabulary.hpp) holds the tokens and their ids; a token it does not know is
 * encoded as the unknown token, with one warning for the whole call.
 */

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include <cognitive/log/report.hpp>          // log::raise, log::warn
#include <cognitive/tensor/core.hpp>         // tensor
#include <cognitive_learn/module.hpp>
#include <cognitive_learn/text/engine/engine_like.hpp>
#include <cognitive_learn/text/token_id.hpp>   // read_flat
#include <cognitive_learn/text/utf8.hpp>
#include <cognitive_learn/text/vocabulary.hpp>

namespace cognitive::learn::text::engine {
    /// What one piece of text is.
    enum class piece_unit {
        character,   ///< one UTF-8 code point
        word         ///< what lies between two delimiters
    };

    /// How `default_engine` cuts text.
    struct default_engine_options {
        piece_unit by = piece_unit::character;
        /// Pieces per token: 1 is the pieces themselves, 2 bigrams, 3 trigrams, ...
        std::size_t n = 1;
        /// Characters that end a word (by == word). Each is one UTF-8 code point.
        std::string delimiters = " \t\r\n";
        /// Written between the pieces of a gram (n > 1); must not be empty then.
        std::string joiner{};
        /// Written between words when decode puts words back (by == word).
        std::string word_separator = " ";
    };

    class default_engine {
    public:
        using options = default_engine_options;
        using unit = piece_unit;

        /// Checks the options now, so a bad option is reported here and not at the first fit().
        explicit default_engine(options opt = {},
                                std::string unknown_token = std::string{vocabulary::default_unknown})
            : options_(std::move(opt)), vocabulary_(std::move(unknown_token)) {
            validate(options_, "default_engine");
        }

        /// Adds the tokens of `text` that the vocabulary does not have yet.
        void fit(std::string_view text) {
            for (const std::string& token : segment(text, options_)) vocabulary_.add(token);
        }

        /// The ids of `text`, one per token, as a 1-d tensor (empty text gives an empty tensor).
        tensor<std::int64_t> encode(std::string_view text) const {
            const std::vector<std::string> tokens = segment(text, options_);
            if (!tokens.empty() && vocabulary_.untrained()) {
                log::warn<log::code::text_not_fitted>("default_engine::encode()");
            }

            std::vector<std::int64_t> ids;
            ids.reserve(tokens.size());
            std::size_t unknown = 0;
            for (const std::string& token : tokens) {
                const auto id = vocabulary_.find(token);
                if (!id) ++unknown;
                ids.push_back(id.value_or(vocabulary::unknown_id));
            }
            if (unknown > 0) {
                log::warn<log::code::text_tokens_unknown>("default_engine::encode()", unknown,
                                                          tokens.size());
            }
            return tensor<std::int64_t>::from_flat({ids.size()}, std::span<const std::int64_t>(ids));
        }

        /// The text of `ids` (any shape, read in row-major order). An id that is not in the
        /// vocabulary is an error.
        std::string decode(const tensor<std::int64_t>& ids) const {
            std::vector<std::string> tokens;
            tokens.reserve(ids.size());
            for (const std::int64_t id : read_flat(ids)) {
                const auto token = vocabulary_.token_of(id);
                if (!token) {
                    log::raise<log::code::text_id_unknown>("default_engine::decode()", id,
                                                           vocabulary_.size());
                }
                tokens.emplace_back(*token);
            }
            return join(tokens, options_);
        }

        /// Number of ids in use, the unknown token included.
        std::size_t vocab_size() const noexcept { return vocabulary_.size(); }

        const vocabulary& vocab() const noexcept { return vocabulary_; }
        const options& config() const noexcept { return options_; }

    private:
        /// Stops with an error if the options cannot cut text. `where` names the caller in the report.
        static void validate(const options& opt, std::string_view where) {
            if (opt.n < 1) log::raise<log::code::text_n_invalid>(where, opt.n);
            if (opt.by == piece_unit::word && opt.delimiters.empty()) {
                log::raise<log::code::text_delimiters_empty>(where);
            }
            if (opt.n > 1 && opt.joiner.empty()) log::raise<log::code::text_joiner_empty>(where);
        }

        /// Splits `text` at every occurrence of `separator` (not empty); empty parts are kept.
        static std::vector<std::string> split_at(std::string_view text, std::string_view separator) {
            std::vector<std::string> parts;
            std::size_t from = 0;
            for (;;) {
                const std::size_t hit = text.find(separator, from);
                if (hit == std::string_view::npos) break;
                parts.emplace_back(text.substr(from, hit - from));
                from = hit + separator.size();
            }
            parts.emplace_back(text.substr(from));
            return parts;
        }

        /// The pieces of `text`: characters or words, before they are grouped into grams.
        static std::vector<std::string> pieces(std::string_view text, const options& opt) {
            std::vector<std::string> out;

            if (opt.by == piece_unit::character) {
                for (const std::string_view character : utf8::code_points(text)) {
                    out.emplace_back(character);
                }
                return out;
            }

            // Words: the delimiters are code points, so a multi-byte delimiter is never cut in the middle.
            std::unordered_set<std::string_view> delimiter;
            for (const std::string_view character : utf8::code_points(opt.delimiters)) {
                delimiter.insert(character);
            }

            std::size_t word_start = 0;
            bool in_word = false;
            for (std::size_t at = 0; at < text.size();) {
                const std::size_t size = utf8::code_point_size(text, at);
                if (delimiter.count(text.substr(at, size))) {
                    if (in_word) out.emplace_back(text.substr(word_start, at - word_start));
                    in_word = false;
                } else if (!in_word) {
                    word_start = at;
                    in_word = true;
                }
                at += size;
            }
            if (in_word) out.emplace_back(text.substr(word_start));
            return out;
        }

        /// The tokens of `text`: its pieces, grouped n by n with `joiner` between them.
        /// Fewer than n pieces make one shorter gram, so no text is lost.
        static std::vector<std::string> segment(std::string_view text, const options& opt) {
            std::vector<std::string> parts = pieces(text, opt);
            if (opt.n == 1 || parts.empty()) return parts;

            const std::size_t width = parts.size() < opt.n ? parts.size() : opt.n;
            const std::size_t count = parts.size() - width + 1;
            std::vector<std::string> grams;
            grams.reserve(count);
            for (std::size_t first = 0; first < count; ++first) {
                std::string gram = parts[first];
                for (std::size_t k = 1; k < width; ++k) {
                    gram += opt.joiner;
                    gram += parts[first + k];
                }
                grams.push_back(std::move(gram));
            }
            return grams;
        }

        /// Text from tokens made by `segment` with the same options (see the file comment for what is lost).
        static std::string join(const std::vector<std::string>& tokens, const options& opt) {
            // Back to pieces. Grams overlap by n - 1 pieces: the first piece of every gram, then every
            // piece of the last one, gives each piece exactly once.
            std::vector<std::string> parts;
            if (opt.n == 1) {
                parts = tokens;
            } else {
                for (std::size_t i = 0; i < tokens.size(); ++i) {
                    if (i + 1 < tokens.size()) {
                        const std::size_t hit = tokens[i].find(opt.joiner);
                        parts.push_back(tokens[i].substr(0, hit));   // npos: the whole token
                    } else {
                        for (std::string& piece : split_at(tokens[i], opt.joiner)) {
                            parts.push_back(std::move(piece));
                        }
                    }
                }
            }

            const std::string_view glue =
                opt.by == piece_unit::word ? std::string_view{opt.word_separator} : std::string_view{};
            std::string text;
            for (std::size_t i = 0; i < parts.size(); ++i) {
                if (i > 0) text += glue;
                text += parts[i];
            }
            return text;
        }

        options options_;
        vocabulary vocabulary_;
    };

    static_assert(engine_like<default_engine>);
}
