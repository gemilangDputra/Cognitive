# Layers

Namespace: `cognitive::learn::nn`. Headers: `<cognitive_learn/nn/layers/NAME.hpp>`. Every layer owns its parameters.

## Common interface

| Member | Meaning |
|---|---|
| `layer(x)` | Forward pass |
| `parameters()` | `std::vector<tensor*>` |
| `num_parameters()` | Trainable scalar count |
| `train(mode = true)`, `eval()`, `training()` | Mode (affects dropout and batch norm) |

The last template argument of a layer selects the device.

## Linear and shape

| Layer | Constructor |
|---|---|
| `linear<T>` | `(in, out, batch_layout = columns)` |
| `flatten<T>` | `(start_dim = 1, end_dim = -1)` |
| `embedding<T>` | `(num_embeddings, dim, padding_idx = nullopt)` |

`linear` in `columns` layout takes `(in, batch)`; in `batch_first` it takes `(batch, in)`.

## Convolution and pooling (batch first)

| Layer | Constructor |
|---|---|
| `conv1d`, `conv2d`, `conv3d` | `(in, out, kernel, stride = 1, padding = 0, dilation = 1, groups = 1)`; arrays also accepted |
| `transposed_conv1d/2d/3d` | `(in, out, kernel, stride = 1, padding = 0, output_padding = 0, dilation = 1, groups = 1)` |
| `pointwise_conv1d/2d/3d` | `(in, out)` |
| `max_pool1d/2d/3d` | `(kernel, stride = 0, padding = 0, dilation = 1, ceil_mode = false)` |
| `avg_pool1d/2d/3d` | `(kernel, stride = 0, padding = 0, ceil_mode = false, count_include_pad = true)` |
| `global_avg_pool<T>` | `(keepdim = false)` |

Convolution layers accept a backend as the second template argument: `conv2d<float, cognitive::backend::native>`.

## Activations and regularization

`relu<T>`, `sigmoid<T>`, `tanh<T>`, `gelu<T>`, `softplus<T>` take no arguments. `softmax<T>(dim = -1)`, `dropout<T>(p = 0.5)`.

## Normalization

| Layer | Constructor |
|---|---|
| `batch_norm<T>` | `(features, eps = 1e-5, momentum = 0.1, affine = true, batch_layout = columns)` |
| `layer_norm<T>` | `(features or shape, eps = 1e-5, affine = true, batch_layout = columns)` |

## Recurrent

`rnn<T>`, `lstm<T>`, `gru<T>`: `(input, hidden, recurrent_options = {})`. Options: `num_layers`, `bidirectional`, `batch_first`, `bias`, `dropout`, `nonlinearity`. `layer(x)` returns the output; `layer.run(x)` also returns the final states.

## Attention and position

| Layer | Constructor |
|---|---|
| `scaled_dot_product_attention<T>` | `(attention_options = {})` |
| `multi_head_attention<T>` | `(embed, num_heads, options = {}, context = 0)` |
| `self_attention<T>`, `cross_attention<T>` | `(embed, num_heads = 1, options = {})` |
| `positional_encoding<T>` | `(offset = 0)` |
| `rotary_embedding<T>` | `(offset = 0, base = 10000.0)` |

## Transformers

| Layer | Constructor |
|---|---|
| `transformer_encoder_layer<T>` | `(embed, feed_forward, options = {})` |
| `transformer_decoder_layer<T>` | `(embed, feed_forward, options = {})` |
| `transformer_encoder<T>` | `(num_layers, embed, feed_forward, options = {})` |
| `transformer_decoder<T>` | `(num_layers, embed, feed_forward, options = {})` |

`cross_attention` and the decoders take two inputs, so they cannot be used in `sequential`.

## Custom layers

Derive from `nn::module<Derived, T>` and provide `forward` and `collect_parameters`:

```cpp
#include <cognitive_learn/nn/module.hpp>
using cognitive::tensor;

class scale : public cognitive::learn::nn::module<scale, float> {
public:
    tensor<float> forward(const tensor<float>& x) { return x * k_; }
    void collect_parameters(std::vector<tensor<float>*>& out) { out.push_back(&k_); }
private:
    tensor<float> k_ = tensor<float>::ones({1}, cognitive::autograd::requires_grad);
};
```

See [Containers](container.md).
