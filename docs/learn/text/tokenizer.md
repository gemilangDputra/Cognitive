# Tokenizer

Header: `<cognitive_learn/text/tokenizer.hpp>`. Namespace: `cognitive::learn::text`.

## Syntax

```cpp
template<engine::engine_like Engine = engine::default_engine> class tokenizer;

tokenizer& fit(std::string_view text);
tensor<T> encode<T = std::int64_t>(std::string_view text) const;
std::string decode(const tensor<T>& ids, id_rounding rounding = id_rounding::nearest) const;
std::size_t vocab_size() const;
Engine& engine() noexcept;
```

## Behavior

- `encode` returns a 1-D tensor. An id that `T` cannot hold exactly is an error.
- `decode` reads any shape in row-major order. With `nearest`, fractions are rounded with one warning; with `reject`, they are errors. NaN and Inf are always errors.

## Example

```cpp
cognitive::learn::text::tokenizer<> tok;   // character level
tok.fit("hello world");
auto ids = tok.encode<float>("hello");
auto text = tok.decode(ids);               // "hello"
```

## See also

[Engines](tokenizer_engine.md), [Vocabulary](vocabulary.md)
