# Transformer

## Syntax

```cpp
transformer_encoder_layer(x, weights, opt, mask);
transformer_encoder(x, layers, opt, mask, final_norm);
transformer_decoder_layer(x, memory, weights, opt, target_mask, memory_mask);
transformer_decoder(x, memory, layers, opt, target_mask, memory_mask, final_norm);
```

`layers` is a `std::vector` of weight structs; arguments after it are optional.

## Options (`transformer_options`)

| Field | Default |
|---|---|
| `num_heads` | 1 |
| `dropout` | 0.0 |
| `training` | true |
| `norm_first` | false (post-norm) |
| `activation` | `feed_forward_activation::relu` (or `gelu`) |
| `eps` | 1e-5 |
| `rotary`, `causal` | false |

`transformer_decoder_options` adds `causal_target` (true).

## Weights

`transformer_encoder_weights` holds `self_attention`, `feed_forward` (`weight1`, `bias1`, `weight2`, `bias2`), `norm1`, `norm2`. The decoder adds `cross_attention` and `norm3`.

## Example

Building weights by hand is verbose; the [layer form](../nn/layer.md#transformers) does it for you:

```cpp
namespace nn = cognitive::learn::nn;
nn::transformer_encoder_layer<float> layer(16, 32, {.num_heads = 4});
auto x = cognitive::tensor<float>::randn({2, 5, 16});
auto y = cognitive::learn::functional::transformer_encoder_layer(x, layer.weights(), {.num_heads = 4});
```
