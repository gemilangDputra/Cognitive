#pragma once

/**
 * @file text/engine/bpe_engine.hpp
 * @brief Byte-pair encoding: an engine that learns its own subwords from the text it is fitted on.
 *
 *     bpe_engine eng({.vocab_size = 300});
 *     eng.fit(corpus);                 // learns the characters, then merges the most frequent
 *                                      // neighbouring pair again and again
 *     eng.encode("lower");             // tensor<int64>: e.g. "low" "er"
 *     eng.decode(ids);                 // "lower"
 *
 * How it works
 *   1. The text is cut into chunks: each chunk is the whitespace in front of a word plus the
 *      word itself (" cat", "  dog", "\n"). A merge never crosses a chunk, so a subword is never
 *      half of one word and half of the next, and the spaces stay part of the tokens.
 *   2. Every chunk starts as its UTF-8 characters (text/utf8.hpp); each character is a token.
 *   3. Training counts every neighbouring pair of tokens over the whole text and merges the most
 *      frequent one into a new token, then counts again, until the vocabulary has `vocab_size`
 *      ids or no pair is left that occurs `min_frequency` times. Ties go to the smaller ids, so
 *      the same text always gives the same vocabulary.
 *   4. Encoding cuts a chunk into characters and applies the learned merges, the earliest learned
 *      first, until none applies.
 *
 * Because whitespace is kept inside the tokens, decoding is exact: the tokens put end to end are
 * the text. The only loss is a character the engine never saw while fitting: it becomes the
 * unknown token (id 0, with one warning per encode call) and decodes as that token's text.
 *
 * `fit` can be called again with more text: the merges already learned stay, the ids stay, and
 * new characters and new merges get new ids until `vocab_size` is reached.
 *
 * The options (`bpe_engine_options`) belong to this engine alone; the tokenizer and the
 * vocabulary know nothing about them. Cost of `fit` is about (merges x distinct chunks x chunk
 * length): meant for corpora of a size that fits in memory, not for streaming training.
 */

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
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
    /// How `bpe_engine` learns.
    struct bpe_engine_options {
        /// Number of ids to reach, the unknown token and the single characters included. Training
        /// stops there. A value at or below the number of characters learns no merge at all.
        std::size_t vocab_size = 1000;
        /// A pair of tokens is merged only if it occurs at least this often (at least 1).
        std::size_t min_frequency = 2;
    };

    class bpe_engine {
    public:
        using options = bpe_engine_options;

        /// Checks the options now, so a bad option is reported here and not at the first fit().
        explicit bpe_engine(options opt = {},
                            std::string unknown_token = std::string{vocabulary::default_unknown})
            : options_(std::move(opt)), vocabulary_(std::move(unknown_token)) {
            if (options_.min_frequency < 1) {
                log::raise<log::code::text_min_frequency_invalid>("bpe_engine", options_.min_frequency);
            }
        }

        /// Learns the characters of `text` and then merges, until the vocabulary is full.
        void fit(std::string_view text) {
            // Distinct chunks with how often each occurs, in the order they first appear
            // (the order of `words` never depends on the hash table, so training is repeatable).
            std::unordered_map<std::string_view, std::size_t> slot;
            std::vector<word> words;
            for (const std::string_view piece : chunks(text)) {
                const auto [it, added] = slot.try_emplace(piece, words.size());
                if (added) {
                    word w;
                    for (const std::string_view character : utf8::code_points(piece)) {
                        w.symbols.push_back(vocabulary_.add(character));
                    }
                    apply_merges(w.symbols);   // what earlier fits already learned
                    words.push_back(std::move(w));
                }
                ++words[it->second].count;
            }

            while (vocabulary_.size() < options_.vocab_size) {
                const auto best = most_frequent_pair(words);
                if (!best || best->second < options_.min_frequency) break;

                const pair_ids pair = best->first;
                const std::string merged = std::string{*vocabulary_.token_of(pair.left)} +
                                           std::string{*vocabulary_.token_of(pair.right)};
                const std::int64_t id = vocabulary_.add(merged);   // may already exist: same id
                merges_.emplace(pair, merge{merges_.size(), id});
                for (word& w : words) merge_pair(w.symbols, pair, id);
            }
        }

        /// The ids of `text`, one per token, as a 1-d tensor (empty text gives an empty tensor).
        tensor<std::int64_t> encode(std::string_view text) const {
            if (!text.empty() && vocabulary_.untrained()) {
                log::warn<log::code::text_not_fitted>("bpe_engine::encode()");
            }

            // A chunk that comes twice is cut once.
            std::unordered_map<std::string_view, std::vector<std::int64_t>> cut;
            std::vector<std::int64_t> ids;
            for (const std::string_view piece : chunks(text)) {
                auto it = cut.find(piece);
                if (it == cut.end()) {
                    std::vector<std::int64_t> symbols;
                    for (const std::string_view character : utf8::code_points(piece)) {
                        symbols.push_back(vocabulary_.id_of(character));
                    }
                    apply_merges(symbols);
                    it = cut.emplace(piece, std::move(symbols)).first;
                }
                ids.insert(ids.end(), it->second.begin(), it->second.end());
            }

            std::size_t unknown = 0;
            for (const std::int64_t id : ids) unknown += (id == vocabulary::unknown_id);
            if (unknown > 0) {
                log::warn<log::code::text_tokens_unknown>("bpe_engine::encode()", unknown, ids.size());
            }
            return tensor<std::int64_t>::from_flat({ids.size()}, std::span<const std::int64_t>(ids));
        }

        /// The text of `ids` (any shape, read in row-major order). An id that is not in the
        /// vocabulary is an error.
        std::string decode(const tensor<std::int64_t>& ids) const {
            std::string text;
            for (const std::int64_t id : read_flat(ids)) {
                const auto token = vocabulary_.token_of(id);
                if (!token) {
                    log::raise<log::code::text_id_unknown>("bpe_engine::decode()", id,
                                                           vocabulary_.size());
                }
                text += *token;
            }
            return text;
        }

        /// Number of ids in use, the unknown token included.
        std::size_t vocab_size() const noexcept { return vocabulary_.size(); }

        /// Number of merges learned so far.
        std::size_t merge_count() const noexcept { return merges_.size(); }

        const vocabulary& vocab() const noexcept { return vocabulary_; }
        const options& config() const noexcept { return options_; }

    private:
        struct pair_ids {
            std::int64_t left;
            std::int64_t right;
            bool operator==(const pair_ids&) const noexcept = default;
        };

        struct pair_hash {
            std::size_t operator()(const pair_ids& p) const noexcept {
                const std::size_t a = std::hash<std::int64_t>{}(p.left);
                const std::size_t b = std::hash<std::int64_t>{}(p.right);
                return a ^ (b + 0x9e3779b97f4a7c15ULL + (a << 6) + (a >> 2));
            }
        };

        /// A learned merge: `rank` is the order it was learned in, `id` the token it makes.
        struct merge {
            std::size_t rank;
            std::int64_t id;
        };

        /// A distinct chunk of the training text, as tokens, and how many times it occurs.
        struct word {
            std::vector<std::int64_t> symbols;
            std::size_t count = 0;
        };

        static bool is_space(char c) noexcept {
            return c == ' ' || c == '\t' || c == '\r' || c == '\n';
        }

        /// Cuts `text` into chunks: whitespace, then the word after it. Put end to end, the chunks
        /// are the text. (A whitespace byte never occurs inside a multi-byte UTF-8 character.)
        static std::vector<std::string_view> chunks(std::string_view text) {
            std::vector<std::string_view> out;
            for (std::size_t start = 0; start < text.size();) {
                std::size_t end = start;
                while (end < text.size() && is_space(text[end])) ++end;
                while (end < text.size() && !is_space(text[end])) ++end;
                out.push_back(text.substr(start, end - start));
                start = end;
            }
            return out;
        }

        /// The pair that occurs most often over all words (ties: the smaller ids), with its count.
        std::optional<std::pair<pair_ids, std::size_t>> most_frequent_pair(
            const std::vector<word>& words) const {
            std::unordered_map<pair_ids, std::size_t, pair_hash> count;
            for (const word& w : words) {
                for (std::size_t i = 0; i + 1 < w.symbols.size(); ++i) {
                    count[{w.symbols[i], w.symbols[i + 1]}] += w.count;
                }
            }

            std::optional<std::pair<pair_ids, std::size_t>> best;
            for (const auto& [pair, n] : count) {
                const bool better =
                    !best || n > best->second ||
                    (n == best->second && (pair.left < best->first.left ||
                                           (pair.left == best->first.left && pair.right < best->first.right)));
                if (better) best = std::pair{pair, n};
            }
            return best;
        }

        /// Replaces every `pair` in `symbols` (left to right, no overlap) by `id`.
        static void merge_pair(std::vector<std::int64_t>& symbols, pair_ids pair, std::int64_t id) {
            std::size_t out = 0;
            for (std::size_t i = 0; i < symbols.size(); ++out) {
                if (i + 1 < symbols.size() && symbols[i] == pair.left && symbols[i + 1] == pair.right) {
                    symbols[out] = id;
                    i += 2;
                } else {
                    symbols[out] = symbols[i];
                    ++i;
                }
            }
            symbols.resize(out);
        }

        /// Applies the learned merges to `symbols`, the earliest learned first, until none applies.
        void apply_merges(std::vector<std::int64_t>& symbols) const {
            while (symbols.size() > 1) {
                const merge* first = nullptr;
                pair_ids which{};
                for (std::size_t i = 0; i + 1 < symbols.size(); ++i) {
                    const pair_ids pair{symbols[i], symbols[i + 1]};
                    const auto it = merges_.find(pair);
                    if (it != merges_.end() && (!first || it->second.rank < first->rank)) {
                        first = &it->second;
                        which = pair;
                    }
                }
                if (!first) return;
                merge_pair(symbols, which, first->id);
            }
        }

        options options_;
        vocabulary vocabulary_;
        std::unordered_map<pair_ids, merge, pair_hash> merges_;
    };

    static_assert(engine_like<bpe_engine>);
}
