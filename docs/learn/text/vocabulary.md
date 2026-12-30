# Vocabulary

Header: `<cognitive_learn/text/vocabulary.hpp>`. Namespace: `cognitive::learn::text`.

Maps tokens to dense ids. Id 0 is always the unknown token (`<unk>` by default).

| Member | Returns |
|---|---|
| `vocabulary(unknown_token = "<unk>")` | |
| `add(token)` | Id (existing tokens keep theirs) |
| `find(token)` | `std::optional<std::int64_t>` |
| `id_of(token)` | Id, or 0 if unknown |
| `token_of(id)` | `std::optional<std::string_view>` |
| `contains(token)`, `size()`, `untrained()` | |
| `unknown_token()`, `table()` | |
| `clear()` | Keeps only the unknown token |

```cpp
cognitive::learn::text::vocabulary v;
auto id = v.add("cat");        // 1
auto other = v.id_of("dog");   // 0
```

Engines expose theirs read-only through `vocab()`.
