# Tokenizer Engines

Namespace: `cognitive::learn::text::engine`. Headers under `<cognitive_learn/text/engine/>`.

An engine satisfies `engine_like`: `fit(text)`, `encode(text) -> tensor<std::int64_t>`, `decode(ids) -> std::string`, `vocab_size()`.

## default_engine

Characters (UTF-8 code points) or words.

| Option | Default |
|---|---|
| `by` | `piece_unit::character` (or `word`) |
| `n` | 1 (2 = bigrams) |
| `delimiters` | space, tab, `\r`, `\n` |
| `joiner` | empty; required when `n > 1` |
| `word_separator` | `" "` |

Character decoding is exact. Word decoding normalizes separators.

## bpe_engine

Byte-pair encoding learned from your text.

| Option | Default |
|---|---|
| `vocab_size` | 1000 |
| `min_frequency` | 2 |

It also provides `merge_count()`. Calling `fit` again keeps existing ids. Decoding is exact except for characters never seen during `fit`, which become the unknown token.

## Example

```cpp
#include <cognitive_learn/text/tokenizer.hpp>
#include <cognitive_learn/text/engine/bpe_engine.hpp>
namespace text = cognitive::learn::text;

text::tokenizer<text::engine::bpe_engine> tok(text::engine::bpe_engine({.vocab_size = 300}));
tok.fit("low lower lowest");
auto ids = tok.encode("lower");
```

There is no API to save or load a learned vocabulary and merges as a file.
