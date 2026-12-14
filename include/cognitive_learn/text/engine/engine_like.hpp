#pragma once

/**
 * @file text/engine/engine_like.hpp
 * @brief What a type must do to be the engine of a `tokenizer`.
 *
 * An engine owns its vocabulary and works with tensors of int64 token ids:
 *   fit(text)                         learns the tokens of text
 *   encode(text) -> tensor<int64>     ids of text
 *   decode(ids) -> string             text of the ids
 *   vocab_size() -> size_t            number of ids in use
 */

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include <cognitive/tensor/core.hpp>
#include <cognitive_learn/module.hpp>

namespace cognitive::learn::text::engine {
    template<class E>
    concept engine_like = requires(E& mutable_engine, const E& engine, std::string_view text,
                                   const tensor<std::int64_t>& ids) {
        { mutable_engine.fit(text) }   -> std::same_as<void>;
        { engine.encode(text) }        -> std::same_as<tensor<std::int64_t>>;
        { engine.decode(ids) }         -> std::same_as<std::string>;
        { engine.vocab_size() }        -> std::same_as<std::size_t>;
    };
}