#pragma once

/**
 * @file text/vocabulary.hpp
 * @brief The tokens an engine knows and the id of each one.
 *
 * The vocabulary is a hash table, `std::unordered_map<std::string, std::int64_t>`, from a token to
 * its id, so finding a token costs one hash lookup (and a `std::string_view` can be looked up
 * without building a string). The other way, from an id to its token, is a plain array because ids
 * are dense: 0, 1, 2, ... in the order the tokens were added.
 *
 * Id 0 always belongs to the unknown token (`<unk>` unless another is given). A token the
 * vocabulary has never seen is encoded as that id instead of failing.
 */

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <cognitive_learn/module.hpp>

namespace cognitive::learn::text {
    class vocabulary {
    public:
        /// The token an unseen token becomes, unless the vocabulary is built with another.
        static constexpr std::string_view default_unknown = "<unk>";

        /// Id of the unknown token.
        static constexpr std::int64_t unknown_id = 0;

        explicit vocabulary(std::string unknown_token = std::string{default_unknown}) {
            add(std::move(unknown_token));
        }

        /// Number of ids in use, the unknown token included.
        std::size_t size() const noexcept { return tokens_.size(); }

        /// True when nothing but the unknown token is in the vocabulary (nothing was learned yet).
        bool untrained() const noexcept { return tokens_.size() <= 1; }

        const std::string& unknown_token() const noexcept { return tokens_.front(); }

        bool contains(std::string_view token) const { return ids_.find(token) != ids_.end(); }

        /// The id of `token`, or nothing if it is not in the vocabulary.
        std::optional<std::int64_t> find(std::string_view token) const {
            const auto it = ids_.find(token);
            if (it == ids_.end()) return std::nullopt;
            return it->second;
        }

        /// The id of `token`, or the id of the unknown token if it is not in the vocabulary.
        std::int64_t id_of(std::string_view token) const {
            return find(token).value_or(unknown_id);
        }

        /// The token with this id, or nothing if the id is not in use.
        std::optional<std::string_view> token_of(std::int64_t id) const {
            if (id < 0 || static_cast<std::uint64_t>(id) >= tokens_.size()) return std::nullopt;
            return std::string_view{tokens_[static_cast<std::size_t>(id)]};
        }

        /// Adds `token` and returns its id; a token already there keeps its id.
        std::int64_t add(std::string_view token) {
            if (const auto known = find(token)) return *known;
            const auto id = static_cast<std::int64_t>(tokens_.size());
            tokens_.emplace_back(token);
            ids_.emplace(tokens_.back(), id);
            return id;
        }

        /// Forgets every token but the unknown one.
        void clear() {
            std::string unknown = std::move(tokens_.front());
            tokens_.clear();
            ids_.clear();
            add(std::move(unknown));
        }

        /// The token-to-id table (read only).
        const auto& table() const noexcept { return ids_; }

    private:
        /// Lets the table be searched with a string_view, without making a std::string first.
        struct string_hash {
            using is_transparent = void;
            std::size_t operator()(std::string_view text) const noexcept {
                return std::hash<std::string_view>{}(text);
            }
        };

        std::unordered_map<std::string, std::int64_t, string_hash, std::equal_to<>> ids_;
        std::vector<std::string> tokens_;   // tokens_[id] is the token of id
    };
}
