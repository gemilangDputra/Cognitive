// The text module of cognitive_learn: vocabulary, utf8, default_engine, bpe_engine, tokenizer.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <spdlog/sinks/ostream_sink.h>

#include <cognitive_learn/text/engine/bpe_engine.hpp>
#include <cognitive_learn/text/engine/default_engine.hpp>
#include <cognitive_learn/text/tokenizer.hpp>
#include <cognitive_learn/text/utf8.hpp>

#include "check.hpp"

using cognitive::tensor;
using cognitive::learn::text::id_rounding;
using cognitive::learn::text::tokenizer;
using cognitive::learn::text::vocabulary;
namespace utf8 = cognitive::learn::text::utf8;
namespace engine = cognitive::learn::text::engine;
using engine::bpe_engine;
using engine::default_engine;
using unit = engine::piece_unit;
namespace lg = cognitive::log;

using strings = std::vector<std::string>;

// CHECK_EQ prints both sides when they differ.
template<class S>
static std::ostream& operator<<(std::ostream& out, const std::vector<S>& tokens) {
    out << '[';
    for (std::size_t i = 0; i < tokens.size(); ++i) out << (i ? ", \"" : "\"") << tokens[i] << '"';
    return out << ']';
}

// Every log line goes into `captured`, so a test can look for a warning by its code.
static std::ostringstream captured;

static void capture_logs() {
    auto sink = std::make_shared<spdlog::sinks::ostream_sink_mt>(captured);
    auto logger = std::make_shared<spdlog::logger>("learn_text_test", sink);
    logger->set_pattern("%v");
    lg::set_logger(logger);
    lg::set_level(spdlog::level::warn);
}

static bool logged(const std::string& code) {
    return captured.str().find(code) != std::string::npos;
}

template<class T>
static tensor<T> of(std::vector<T> values) {
    return tensor<T>::from_flat({values.size()}, std::span<const T>(values));
}

// ---- vocabulary -------------------------------------------------------------------------------

static void vocabulary_basics() {
    vocabulary vocab;
    CHECK_EQ(vocab.size(), std::size_t{1});
    CHECK(vocab.untrained());
    CHECK_EQ(vocab.unknown_token(), std::string("<unk>"));
    CHECK_EQ(vocab.find("<unk>").value_or(-1), std::int64_t{0});

    CHECK_EQ(vocab.add("cat"), std::int64_t{1});
    CHECK_EQ(vocab.add("dog"), std::int64_t{2});
    CHECK_EQ(vocab.add("cat"), std::int64_t{1});   // already there: same id
    CHECK_EQ(vocab.size(), std::size_t{3});
    CHECK(!vocab.untrained());

    CHECK(vocab.contains("dog"));
    CHECK(!vocab.contains("bird"));
    CHECK_EQ(vocab.id_of("dog"), std::int64_t{2});
    CHECK_EQ(vocab.id_of("bird"), vocabulary::unknown_id);   // unseen: the unknown id
    CHECK(!vocab.find("bird").has_value());

    CHECK_EQ(std::string(*vocab.token_of(2)), std::string("dog"));
    CHECK(!vocab.token_of(3).has_value());
    CHECK(!vocab.token_of(-1).has_value());

    vocab.clear();
    CHECK_EQ(vocab.size(), std::size_t{1});
    CHECK(!vocab.contains("cat"));
    CHECK_EQ(vocab.add("cat"), std::int64_t{1});   // ids start over

    vocabulary custom("[UNK]");
    CHECK_EQ(custom.unknown_token(), std::string("[UNK]"));
    CHECK_EQ(custom.id_of("anything"), std::int64_t{0});
}

// ---- utf8 -------------------------------------------------------------------------------------

static void utf8_code_points() {
    using views = std::vector<std::string_view>;
    CHECK_EQ(utf8::code_points("abc"), (views{"a", "b", "c"}));
    CHECK_EQ(utf8::code_points("").size(), std::size_t{0});
    CHECK_EQ(utf8::code_points("h\xC3\xA9y"), (views{"h", "\xC3\xA9", "y"}));
    CHECK_EQ(utf8::code_points("\xE6\x97\xA5\xE6\x9C\xAC").size(), std::size_t{2});
    // Invalid bytes are kept, one piece each.
    CHECK_EQ(utf8::code_points("a\xC3"), (views{"a", "\xC3"}));
    CHECK_EQ(utf8::code_points("\xFF" "b"), (views{"\xFF", "b"}));
}

// ---- default_engine: how it cuts text ---------------------------------------------------------

// Fits on `text` and gives back what the engine would decode for the ids of each token, one by
// one: the tokens as strings.
static strings tokens_of(default_engine& eng, std::string_view text) {
    eng.fit(text);
    strings out;
    const tensor<std::int64_t> ids = eng.encode(text);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        out.emplace_back(*eng.vocab().token_of(ids.at({i})));
    }
    return out;
}

static std::string round_trip(default_engine& eng, std::string_view text) {
    eng.fit(text);
    return eng.decode(eng.encode(text));
}

static void engine_characters() {
    default_engine eng;
    CHECK_EQ(tokens_of(eng, "abc"), (strings{"a", "b", "c"}));
    default_engine empty;
    CHECK_EQ(tokens_of(empty, "").size(), std::size_t{0});

    // UTF-8: one token per code point, never half a character.
    default_engine utf;
    CHECK_EQ(tokens_of(utf, "h\xC3\xA9y"), (strings{"h", "\xC3\xA9", "y"}));
    default_engine bytes;
    CHECK_EQ(tokens_of(bytes, "a\xC3"), (strings{"a", "\xC3"}));

    default_engine mixed;
    CHECK_EQ(round_trip(mixed, "h\xC3\xA9llo wor\xE6\x97\xA5ld"),
             std::string("h\xC3\xA9llo wor\xE6\x97\xA5ld"));
}

static void engine_word_cutting() {
    default_engine eng({.by = unit::word});
    CHECK_EQ(tokens_of(eng, "a cat, a  dog\n"), (strings{"a", "cat,", "a", "dog"}));

    default_engine blank({.by = unit::word});
    CHECK_EQ(tokens_of(blank, "   ").size(), std::size_t{0});

    default_engine punct({.by = unit::word, .delimiters = " ,."});
    CHECK_EQ(tokens_of(punct, "a cat, a dog."), (strings{"a", "cat", "a", "dog"}));

    // A delimiter of several bytes is one character: it does not cut other characters.
    default_engine wide({.by = unit::word, .delimiters = "\xE3\x80\x82"});   // ideographic full stop
    CHECK_EQ(tokens_of(wide, "ab\xE3\x80\x82" "cd\xE3\x80\x83"), (strings{"ab", "cd\xE3\x80\x83"}));

    default_engine dashed({.by = unit::word, .delimiters = " ", .word_separator = "-"});
    CHECK_EQ(round_trip(dashed, "a b c"), std::string("a-b-c"));
}

static void engine_ngram_cutting() {
    default_engine bi({.n = 2, .joiner = "|"});
    CHECK_EQ(tokens_of(bi, "abcd"), (strings{"a|b", "b|c", "c|d"}));
    CHECK_EQ(bi.decode(bi.encode("abcd")), std::string("abcd"));

    // Fewer pieces than n: one shorter gram, so nothing is lost.
    default_engine shorter({.n = 2, .joiner = "|"});
    CHECK_EQ(tokens_of(shorter, "a"), (strings{"a"}));
    CHECK_EQ(round_trip(shorter, "a"), std::string("a"));
    default_engine none({.n = 2, .joiner = "|"});
    CHECK_EQ(none.decode(none.encode("")), std::string());

    default_engine tri({.n = 3, .joiner = "|"});
    CHECK_EQ(tokens_of(tri, "abcde"), (strings{"a|b|c", "b|c|d", "c|d|e"}));
    CHECK_EQ(tri.decode(tri.encode("abcde")), std::string("abcde"));

    default_engine words({.by = unit::word, .n = 3, .joiner = "|"});
    CHECK_EQ(tokens_of(words, "the cat sat on"), (strings{"the|cat|sat", "cat|sat|on"}));
    CHECK_EQ(words.decode(words.encode("the cat sat on")), std::string("the cat sat on"));
}

static void engine_option_errors() {
    lg::set_level(spdlog::level::off);

    CHECK_THROWS(default_engine({.n = 0}), std::invalid_argument);
    CHECK_THROWS(default_engine({.by = unit::word, .delimiters = ""}), std::invalid_argument);
    CHECK_THROWS(default_engine({.n = 2}), std::invalid_argument);   // n > 1 needs a joiner

    // Characters never look at the delimiters.
    default_engine chars({.delimiters = ""});
    CHECK_EQ(chars.vocab_size(), std::size_t{1});
    capture_logs();
}

// ---- default_engine ---------------------------------------------------------------------------

static void engine_round_trip() {
    engine::default_engine eng;
    eng.fit("hello");
    CHECK_EQ(eng.vocab_size(), std::size_t{5});   // <unk> h e l o

    const tensor<std::int64_t> ids = eng.encode("hello");
    CHECK_EQ(ids.size(), std::size_t{5});
    CHECK_EQ(ids.at({0}), std::int64_t{1});   // h
    CHECK_EQ(ids.at({2}), std::int64_t{3});   // l
    CHECK_EQ(ids.at({3}), std::int64_t{3});   // the second l: same id
    CHECK_EQ(eng.decode(ids), std::string("hello"));

    const tensor<std::int64_t> empty = eng.encode("");
    CHECK_EQ(empty.size(), std::size_t{0});
    CHECK_EQ(eng.decode(empty), std::string());

    // Fitting again keeps the ids that exist and gives new ones to new tokens.
    eng.fit("help");
    CHECK_EQ(eng.encode("hello").at({0}), std::int64_t{1});
    CHECK_EQ(eng.vocab_size(), std::size_t{6});
}

static void engine_unknown_and_errors() {
    capture_logs();
    engine::default_engine eng;

    captured.str("");
    eng.encode("abc");   // nothing fitted
    CHECK(logged("[W1016]"));

    eng.fit("ab");
    captured.str("");
    const tensor<std::int64_t> ids = eng.encode("abz");
    CHECK_EQ(ids.at({2}), std::int64_t{0});   // z is unknown
    CHECK(logged("[W1018]"));
    CHECK(logged("1 of 3 token(s)"));
    CHECK_EQ(eng.decode(ids), std::string("ab<unk>"));

    captured.str("");
    eng.encode("ab");   // everything known: nothing to say
    CHECK(captured.str().empty());

    lg::set_level(spdlog::level::off);
    CHECK_THROWS(eng.decode(of<std::int64_t>({1, 9})), std::out_of_range);
    CHECK_THROWS(eng.decode(of<std::int64_t>({-1})), std::out_of_range);
    capture_logs();
}

static void engine_words() {
    engine::default_engine eng({.by = unit::word});
    eng.fit("the cat sat. the dog sat");
    CHECK_EQ(eng.vocab_size(), std::size_t{6});   // <unk> the cat sat. dog sat
    CHECK_EQ(eng.decode(eng.encode("the dog  sat")), std::string("the dog sat"));
}

// ---- tokenizer --------------------------------------------------------------------------------

static void tokenizer_encode_decode_types() {
    tokenizer<> tok;
    tok.fit("hello world");

    const tensor<float> as_float = tok.encode<float>("hello");
    CHECK_EQ(as_float.size(), std::size_t{5});
    CHECK_EQ(as_float.at({0}), 1.0f);
    CHECK_EQ(tok.decode(as_float), std::string("hello"));

    const tensor<double> as_double = tok.encode<double>("world");
    CHECK_EQ(tok.decode(as_double), std::string("world"));

    const tensor<int> as_int = tok.encode<int>("low");
    CHECK_EQ(tok.decode(as_int), std::string("low"));

    const tensor<std::int64_t> as_default = tok.encode("hold");   // int64 unless asked
    CHECK_EQ(tok.decode(as_default), std::string("hold"));

    const tensor<unsigned char> as_byte = tok.encode<unsigned char>("hello");
    CHECK_EQ(tok.decode(as_byte), std::string("hello"));

    CHECK_EQ(tok.vocab_size(), std::size_t{9});   // <unk> h e l o ' ' w r d
}

static void tokenizer_decode_shapes() {
    tokenizer<> tok;
    tok.fit("abcd");   // a=1 b=2 c=3 d=4

    // Any rank is read row by row.
    tensor<float> grid({{1.f, 2.f}, {3.f, 4.f}});
    CHECK_EQ(tok.decode(grid), std::string("abcd"));

    // A view that is not contiguous is read in its own logical order.
    CHECK_EQ(tok.decode(grid.transpose(0, 1)), std::string("acbd"));
    CHECK_EQ(tok.decode(grid.slice(1, 0, 1)), std::string("ac"));   // first column

    tensor<float> scalar = tensor<float>::full({}, 3.0f);
    CHECK_EQ(tok.decode(scalar), std::string("c"));
}

static void tokenizer_rounding() {
    capture_logs();
    tokenizer<> tok;
    tok.fit("abcd");

    // A float out of a model is not exact: it is rounded, with one warning for the call.
    captured.str("");
    CHECK_EQ(tok.decode(of<float>({0.98f, 2.2f, 2.6f})), std::string("abc"));
    CHECK(logged("[W1017]"));
    CHECK(logged("3 value(s)"));
    CHECK(logged("first: 0.98"));

    // Exact values: no warning.
    captured.str("");
    CHECK_EQ(tok.decode(of<float>({1.f, 2.f})), std::string("ab"));
    CHECK(captured.str().empty());

    // Reject refuses the same input.
    lg::set_level(spdlog::level::off);
    CHECK_THROWS(tok.decode(of<float>({0.98f}), id_rounding::reject), std::invalid_argument);
    CHECK_EQ(tok.decode(of<float>({1.f}), id_rounding::reject), std::string("a"));

    // Never rounded, whatever the policy: NaN, Inf, outside the int64 range.
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    CHECK_THROWS(tok.decode(of<float>({nan})), std::invalid_argument);
    CHECK_THROWS(tok.decode(of<float>({inf})), std::invalid_argument);
    CHECK_THROWS(tok.decode(of<float>({-inf})), std::invalid_argument);
    CHECK_THROWS(tok.decode(of<double>({1e30})), std::invalid_argument);
    CHECK_THROWS(tok.decode(of<std::uint64_t>({std::numeric_limits<std::uint64_t>::max()})),
                 std::invalid_argument);

    // Rounds to an id that does not exist: the engine says so.
    CHECK_THROWS(tok.decode(of<float>({41.7f})), std::out_of_range);
    CHECK_THROWS(tok.decode(of<float>({-3.f})), std::out_of_range);
    capture_logs();
}

static void tokenizer_id_overflow() {
    lg::set_level(spdlog::level::off);
    tokenizer<engine::default_engine> tok(engine::default_engine({.by = unit::word}));

    std::string text;
    for (int i = 0; i < 200; ++i) text += "w" + std::to_string(i) + " ";
    tok.fit(text);
    CHECK_EQ(tok.vocab_size(), std::size_t{201});

    // 200 ids fit an int16 and a float, not an int8 (max 127).
    CHECK_EQ(tok.encode<std::int16_t>(text).size(), std::size_t{200});
    CHECK_EQ(tok.encode<float>(text).size(), std::size_t{200});
    CHECK_THROWS(tok.encode<std::int8_t>(text), std::out_of_range);

    // The ids that do fit are fine: the check is per value.
    CHECK_EQ(tok.encode<std::int8_t>("w0 w1 w2").size(), std::size_t{3});
    capture_logs();
}

static void tokenizer_words_and_ngrams() {
    tokenizer<> words(engine::default_engine({.by = unit::word}));
    words.fit("the cat sat on the mat");
    CHECK_EQ(words.vocab_size(), std::size_t{6});
    CHECK_EQ(words.decode(words.encode<float>("the cat on the mat")), std::string("the cat on the mat"));

    tokenizer<> bigrams(engine::default_engine({.by = unit::word, .n = 2, .joiner = "_"}));
    bigrams.fit("the cat sat");   // the_cat cat_sat
    CHECK_EQ(bigrams.vocab_size(), std::size_t{3});
    CHECK_EQ(bigrams.decode(bigrams.encode<double>("the cat sat")), std::string("the cat sat"));
}

// ---- bpe_engine -------------------------------------------------------------------------------

// The tokens of `text` as strings, in order.
static strings bpe_tokens(const bpe_engine& eng, std::string_view text) {
    strings out;
    const tensor<std::int64_t> ids = eng.encode(text);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        out.emplace_back(*eng.vocab().token_of(ids.at({i})));
    }
    return out;
}

static void bpe_learns_merges() {
    capture_logs();
    bpe_engine eng({.vocab_size = 100, .min_frequency = 2});
    eng.fit("low low low low lower lowest newer newer wider");

    CHECK(eng.merge_count() > 0);
    CHECK(eng.vocab_size() > std::size_t{1});

    // The most frequent word becomes (almost) one token; the chunk keeps its leading space.
    const strings low = bpe_tokens(eng, " low");
    CHECK_EQ(low.size(), std::size_t{1});
    CHECK_EQ(low[0], std::string(" low"));

    // Fewer tokens than characters: that is what merging is for.
    const std::string text = "low lower newer";
    CHECK(eng.encode(text).size() < text.size());
    CHECK_EQ(eng.decode(eng.encode(text)), text);
}

static void bpe_is_deterministic() {
    const std::string corpus = "the cat sat on the mat. the cat ate the rat. a cat and a rat sat.";
    bpe_engine a({.vocab_size = 60});
    bpe_engine b({.vocab_size = 60});
    a.fit(corpus);
    b.fit(corpus);
    CHECK_EQ(a.vocab_size(), b.vocab_size());
    CHECK_EQ(a.merge_count(), b.merge_count());
    CHECK_EQ(bpe_tokens(a, corpus), bpe_tokens(b, corpus));
}

static void bpe_stops_at_vocab_size() {
    const std::string corpus = "aaaa bbbb aaaa bbbb aaaa bbbb cccc cccc";

    bpe_engine tiny({.vocab_size = 5, .min_frequency = 1});   // <unk> a b c ' ' is already 5
    tiny.fit(corpus);
    CHECK_EQ(tiny.vocab_size(), std::size_t{5});
    CHECK_EQ(tiny.merge_count(), std::size_t{0});

    bpe_engine limited({.vocab_size = 7, .min_frequency = 1});
    limited.fit(corpus);
    CHECK_EQ(limited.vocab_size(), std::size_t{7});
    CHECK_EQ(limited.merge_count(), std::size_t{2});
    CHECK_EQ(limited.decode(limited.encode(corpus)), corpus);
}

static void bpe_min_frequency() {
    // Every pair occurs once: with min_frequency 2 nothing is merged.
    bpe_engine strict({.vocab_size = 100, .min_frequency = 2});
    strict.fit("abcdef");
    CHECK_EQ(strict.merge_count(), std::size_t{0});
    CHECK_EQ(strict.vocab_size(), std::size_t{7});   // <unk> + 6 characters

    bpe_engine loose({.vocab_size = 100, .min_frequency = 1});
    loose.fit("abcdef");
    CHECK(loose.merge_count() > 0);
    CHECK_EQ(loose.encode("abcdef").size(), std::size_t{1});   // all the way to one token
}

static void bpe_round_trip_is_exact() {
    bpe_engine eng({.vocab_size = 200});
    const std::string text =
        "Hello,  world!\n\tTabs and\r\nnewlines; h\xC3\xA9llo wor\xE6\x97\xA5ld  \n  end  ";
    eng.fit(text);
    CHECK_EQ(eng.decode(eng.encode(text)), text);   // whitespace included, byte for byte

    // Text that was not in the corpus, made of known characters, still comes back exactly.
    const std::string other = "world hello  lend";
    CHECK_EQ(eng.decode(eng.encode(other)), other);

    CHECK_EQ(eng.encode("").size(), std::size_t{0});
    CHECK_EQ(eng.decode(eng.encode("")), std::string());
}

static void bpe_merges_do_not_cross_words() {
    bpe_engine eng({.vocab_size = 200, .min_frequency = 1});
    eng.fit("ab ab ab");
    // "ab" + " ab": no token holds the end of one word and the start of the next.
    for (const std::string& token : bpe_tokens(eng, "ab ab ab")) {
        const std::size_t letters = std::count(token.begin(), token.end(), 'a') +
                                    std::count(token.begin(), token.end(), 'b');
        CHECK(letters <= 2);
    }
}

static void bpe_unknown_characters() {
    capture_logs();
    bpe_engine eng({.vocab_size = 50});

    captured.str("");
    eng.encode("abc");   // nothing fitted
    CHECK(logged("[W1016]"));

    eng.fit("abab abab");
    captured.str("");
    const tensor<std::int64_t> ids = eng.encode("abz");
    CHECK(logged("[W1018]"));
    CHECK_EQ(eng.decode(ids), std::string("ab<unk>"));

    captured.str("");
    eng.encode("abab");   // everything known: nothing to say
    CHECK(captured.str().empty());

    lg::set_level(spdlog::level::off);
    CHECK_THROWS(eng.decode(of<std::int64_t>({9999})), std::out_of_range);
    CHECK_THROWS(eng.decode(of<std::int64_t>({-1})), std::out_of_range);
    capture_logs();
}

static void bpe_fit_again_keeps_ids() {
    bpe_engine eng({.vocab_size = 100, .min_frequency = 2});
    eng.fit("low low low lower lower");
    const tensor<std::int64_t> before = eng.encode("low");
    const std::size_t merges = eng.merge_count();

    eng.fit("new new new newer newer");
    CHECK(eng.merge_count() >= merges);
    CHECK_EQ(eng.encode("low").at({0}), before.at({0}));   // earlier ids did not move
    CHECK_EQ(eng.decode(eng.encode("low new")), std::string("low new"));
}

static void bpe_option_errors() {
    lg::set_level(spdlog::level::off);
    CHECK_THROWS(bpe_engine({.vocab_size = 10, .min_frequency = 0}), std::invalid_argument);
    capture_logs();
}

static void bpe_in_tokenizer() {
    tokenizer<bpe_engine> tok(bpe_engine({.vocab_size = 80}));
    const std::string corpus = "the cat sat on the mat. the cat ate the rat.";
    tok.fit(corpus);

    const tensor<float> ids = tok.encode<float>(corpus);
    CHECK(ids.size() < corpus.size());
    CHECK_EQ(tok.decode(ids), corpus);
    CHECK_EQ(tok.decode(tok.encode<std::int64_t>("the rat sat")), std::string("the rat sat"));
}

// A hand-written engine: the tokenizer works with anything that meets engine_like.
struct byte_engine {
    void fit(std::string_view) {}
    tensor<std::int64_t> encode(std::string_view text) const {
        std::vector<std::int64_t> ids;
        for (const char c : text) ids.push_back(static_cast<unsigned char>(c));
        return tensor<std::int64_t>::from_flat({ids.size()}, std::span<const std::int64_t>(ids));
    }
    std::string decode(const tensor<std::int64_t>& ids) const {
        std::string text;
        for (const std::int64_t id : cognitive::learn::text::read_flat(ids)) {
            text.push_back(static_cast<char>(id));
        }
        return text;
    }
    std::size_t vocab_size() const { return 256; }
};

static void tokenizer_custom_engine() {
    static_assert(engine::engine_like<byte_engine>);
    tokenizer<byte_engine> tok;
    CHECK_EQ(tok.decode(tok.encode<float>("Cognitive")), std::string("Cognitive"));
    CHECK_EQ(tok.vocab_size(), std::size_t{256});
}

int main() {
    capture_logs();
    vocabulary_basics();
    utf8_code_points();
    engine_characters();
    engine_word_cutting();
    engine_ngram_cutting();
    engine_option_errors();
    engine_round_trip();
    engine_unknown_and_errors();
    engine_words();
    tokenizer_encode_decode_types();
    tokenizer_decode_shapes();
    tokenizer_rounding();
    tokenizer_id_overflow();
    tokenizer_words_and_ngrams();
    bpe_learns_merges();
    bpe_is_deterministic();
    bpe_stops_at_vocab_size();
    bpe_min_frequency();
    bpe_round_trip_is_exact();
    bpe_merges_do_not_cross_words();
    bpe_unknown_characters();
    bpe_fit_again_keeps_ids();
    bpe_option_errors();
    bpe_in_tokenizer();
    tokenizer_custom_engine();
    return test::exit_code();
}
