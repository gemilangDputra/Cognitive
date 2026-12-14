#pragma once

/**
 * @file text/tokenizer.hpp
 * @brief `tokenizer<Engine>`: text to a tensor of any element type, and back.
 *
 *     tokenizer<> tok;                                // the default engine: characters
 *     tok.fit("hello world");
 *
 *     auto ids = tok.encode<float>("hello");          // tensor<float>
 *     auto text = tok.decode(ids);                    // "hello"
 *
 * The tokenizer only converts. The engine does the work: it cuts the text, owns the vocabulary and
 * turns tokens into int64 ids and back (see text/engine/engine_like.hpp). Any engine that meets
 * `engine::engine_like` can be plugged in; `engine::default_engine` is the basic one.
 *
 * Element types are duck-typed (see text/token_id.hpp):
 *   encode<T>   needs `static_cast<T>(int64)`. Each id must survive as T; a vocabulary that is too
 *               large for T (more than 2^24 ids for a float) is an error, never a silent change.
 *   decode(t)   needs `static_cast<int64>(T)`. A value that is not whole is rounded to the nearest
 *               id (with one warning per call), or refused with `id_rounding::reject`. NaN, Inf and
 *               values outside the int64 range are always errors.
 */

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <cognitive/log/report.hpp>   // log::raise, log::warn
#include <cognitive/tensor/core.hpp>  // tensor
#include <cognitive_learn/module.hpp>
#include <cognitive_learn/text/engine/default_engine.hpp>
#include <cognitive_learn/text/engine/engine_like.hpp>
#include <cognitive_learn/text/token_id.hpp>

namespace cognitive::learn::text {
    template<engine::engine_like Engine = engine::default_engine>
    class tokenizer {
    public:
        using engine_type = Engine;

        tokenizer() requires std::default_initializable<Engine> = default;

        /// A tokenizer around an engine you made (its options, a vocabulary it already learned, ...).
        explicit tokenizer(Engine engine) : engine_(std::move(engine)) {}

        /// Learns the tokens of `text`. Returns the tokenizer, so calls can be chained.
        tokenizer& fit(std::string_view text) {
            engine_.fit(text);
            return *this;
        }

        /// The ids of `text` as a 1-d tensor of `T` (int64 unless another type is asked for).
        template<encode_dtype_like T = std::int64_t>
        tensor<T> encode(std::string_view text) const {
            const tensor<std::int64_t> ids = engine_.encode(text);
            const std::vector<std::int64_t> wide = read_flat(ids);

            std::vector<T> values;
            values.reserve(wide.size());
            for (const std::int64_t id : wide) {
                const auto exact = exact_from_id<T>(id);
                if (!exact) {
                    log::raise<log::code::text_id_overflow>("tokenizer::encode()", engine_.vocab_size(),
                                                            max_exact_id<T>());
                }
                values.push_back(*exact);
            }
            return tensor<T>::from_flat({values.size()}, std::span<const T>(values));
        }

        /// The text of `ids`: a tensor of any shape and element type, read in row-major order.
        template<decode_dtype_like T>
        std::string decode(const tensor<T>& ids, id_rounding rounding = id_rounding::nearest) const {
            const std::vector<T> values = read_flat(ids);

            std::vector<std::int64_t> wide;
            wide.reserve(values.size());
            std::size_t rounded = 0;
            long double first_from = 0;
            std::int64_t first_to = 0;
            for (const T& value : values) {
                const auto id = nearest_to_id(value);
                if (!id) {
                    log::raise<log::code::text_value_invalid>("tokenizer::decode()",
                                                              static_cast<long double>(value));
                }
                if (!id->exact) {
                    if (rounding == id_rounding::reject) {
                        log::raise<log::code::text_value_not_whole>("tokenizer::decode()",
                                                                    static_cast<long double>(value));
                    }
                    if (rounded++ == 0) {
                        first_from = static_cast<long double>(value);
                        first_to = id->id;
                    }
                }
                wide.push_back(id->id);
            }
            if (rounded > 0) {
                log::warn<log::code::text_values_rounded>("tokenizer::decode()", rounded, first_from,
                                                          first_to);
            }

            return engine_.decode(
                tensor<std::int64_t>::from_flat({wide.size()}, std::span<const std::int64_t>(wide)));
        }

        /// Number of ids in use (the engine's vocabulary).
        std::size_t vocab_size() const { return engine_.vocab_size(); }

        Engine& engine() noexcept { return engine_; }
        const Engine& engine() const noexcept { return engine_; }

    private:
        Engine engine_;
    };
}
