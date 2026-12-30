# Attention

## Syntax

```cpp
scaled_dot_product_attention(q, k, v, const attention_options& opt = {});
scaled_dot_product_attention(q, k, v, mask, const attention_options& opt = {});
self_attention(x, opt);
cross_attention(x, context, opt);
multi_head_attention(query, key, value, std::size_t num_heads,
                     const attention_weights<T, D>& w,
                     const multi_head_options& opt = {}, const tensor<T, D>* mask = nullptr);
```

## Shapes

`q (..., L, D)`, `k (..., S, D)`, `v (..., S, Dv)` give `(..., L, Dv)`.

## Options

| Struct | Fields |
|---|---|
| `attention_options` | `causal`, `dropout`, `training` (default true) |
| `multi_head_options` | `attention`, `rotary`, `rotary_offset` |
| `attention_weights` | `q`, `k`, `v`, `out` `(out, in)`; optional `q_bias`, `k_bias`, `v_bias`, `out_bias` |

## Notes

The mask is **added** to the scores: 0 keeps, `-inf` removes. A fully masked row gives NaN. `self_attention` and `cross_attention` apply no projections.

## Example

```cpp
namespace F = cognitive::learn::functional;
auto x = cognitive::tensor<float>::randn({2, 5, 8});
auto y = F::scaled_dot_product_attention(x, x, x, {.causal = true});
```
