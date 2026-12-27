# Cognitive Learn

New to the module? Start with [Get Started with Cognitive Learn](cognitive_learn/get-started.md).

Neural networks, losses, optimisers and text tokenisation on top of Cognitive's tensor and autograd.
Everything here is built from the tensor API: a layer is a function of tensors, and the backward pass is
the autograd engine's job, so no layer writes its own gradient.

> **Status: experimental.** The module works and is tested in the development environment, but its API may
> still change, and it has not yet been verified on every platform. Use it for experiments and learning.

- [Requirements and build](#requirements-and-build)
- [Concepts](#concepts)
- [Layers and containers](#layers-and-containers)
- [Convolution functions](#convolution-functions)
- [Functional](#functional)
- [Activations](#activations)
- [Data](#data)
- [Losses](#losses)
- [Optimisers](#optimisers)
- [The trainer](#the-trainer)
- [Text](#text)
- [OpenCL](#opencl)
- [Tests](#tests)
- [Limitations](#limitations)

## Requirements and build

Learn is a separate module. It is off by default.

| Requirement | Note |
|---|---|
| C++20 compiler, CMake >= 3.18 | as for the core library |
| spdlog | as for the core library |
| Cognitive core | always included |

Turn it on when configuring CMake:

```bash
cmake -S . -B build -DCOGNITIVE_USE_LEARN=ON
cmake --build build
```

or with the build script:

```bash
./build.sh --release --use-dependency learn
```

Link your program against the `cognitive::learn` target. It depends on `cognitive::cognitive`, so you do not
need to link that separately:

```cmake
target_link_libraries(my_app PRIVATE cognitive::learn)
```

The headers are in `include/cognitive_learn/` and are included with the `cognitive_learn/` prefix, for example
`#include <cognitive_learn/nn/trainer.hpp>`.

## Concepts

**Layout.** `nn::batch_layout` says where the batch dimension sits.

| Layout | One sample | A batch | Class dimension |
|---|---|---|---|
| `columns` (default) | `{features, 1}` | `{features, n}` | 0 |
| `batch_first` | `{features...}` | `{n, features...}` | last (-1) |

`nn::linear`, `nn::layer_norm`, `nn::batch_norm` and `nn::trainer` take the layout as a constructor argument, and the convolution layers always work batch first. Every layer and the trainer of one model must use the same value. The losses and `softmax` take the class dimension explicitly. See `data/layout.hpp`.

**Modules.** A module is a type with `forward(const tensor<T>&)` and `collect_parameters(...)`. Anything that meets that contract works in `sequential` and the trainer. The layers of `nn::` derive from `nn::module<Derived, T>`, which adds `operator()`, `parameters()` and the training mode.

**Training and evaluation modes.** A module starts in training mode. `layer.train()`, `layer.train(false)` and `layer.eval()` change it, and `nn::sequential` passes the change to every layer. `nn::dropout` and `nn::batch_norm` read it. The trainer switches its model itself: training mode in `fit` and `update`, evaluation mode in `predict` and `evaluate`, and it puts the previous mode back afterwards.

**Layers and functional.** Every new operation comes in two forms. `learn::functional::xxx(...)` is a plain function that takes all its inputs (parameters and running statistics included). `nn::xxx<T>` is the layer: it derives from `nn::module`, owns its parameters, and calls the function. See [Functional](#functional).

**Autograd.** Layers only describe the forward computation. `loss.backward()` fills in the gradients of every parameter with `requires_grad`, and the optimiser's `step()` uses them. See the [core get started](cognitive/get-started.md).

**Errors.** Problems are reported through the core log system with a stable code (1001–1055 for this module; the convolution layers also report the core codes 420–426). A message has the form `Cognitive Error in <place>() due to ...`.

## Layers and containers

| Name | Shape | Notes |
|---|---|---|
| `nn::linear<T>(in, out, layout = columns)` | `{in, n}` → `{out, n}`; with `batch_first`, `{n, in}` → `{n, out}` | Weight `{out, in}`, bias `{out, 1}` (`columns`) or `{out}` (`batch_first`). Initialised with `randn / sqrt(in)` |
| `nn::flatten<T>(start_dim = 1, end_dim = -1)` | `{n, ...}` → `{n, ...}` merged | `{N, C, H, W}` → `{N, C·H·W}`, to go from a convolution to `linear`. Dimensions `start_dim..end_dim` are merged |
| `nn::embedding<T>(num, dim, padding_idx = none)` | ids `{...}` → `{..., dim}` | Ids are whole numbers in a `tensor<T>` (what the tokenizer gives); `lookup(ids)` takes other number types. Weight `{num, dim}`, `randn`. The padding row is zero and gets no gradient |
| `nn::dropout<T>(p = 0.5)` | any | Training mode: zeroes with probability `p`, scales the rest by `1/(1-p)`. Evaluation mode: identity |
| `nn::layer_norm<T>(normalized_shape, eps = 1e-5, affine = true, layout = columns)` | `{..., shape}`; `columns`: `{features, n}` | Weight ones, bias zeros. `columns` normalizes dimension 0 (weight and bias `{features, 1}`) |
| `nn::batch_norm<T>(features, eps = 1e-5, momentum = 0.1, affine = true, layout = columns)` | `{features, n}` or `{n, features, ...}` | Batch statistics in training mode, running statistics in evaluation mode. Channels are dimension 0 (`columns`) or 1 (`batch_first`). `running_mean()` and `running_var()` are buffers, not parameters |
| `nn::relu<T>`, `nn::sigmoid<T>`, `nn::tanh<T>`, `nn::gelu<T>` | any | Stateless wrappers over the activations |
| `nn::softmax<T>(dim = -1)` | any | Use `dim = 0` for `{classes, n}` |
| `nn::conv1d<T, B = automatic>(in, out, kernel, stride = 1, padding = 0, dilation = 1, groups = 1)` | `{C, L}` or `{N, C, L}` | See [conv1d](#conv1d) |
| `nn::conv2d<T>(in, out, kernel, stride = 1, padding = 0, dilation = 1, groups = 1)` | `{C, H, W}` or `{N, C, H, W}` | See [conv2d and conv3d](#conv2d-and-conv3d) |
| `nn::conv3d<T>(...)` | `{C, D, H, W}` or `{N, C, D, H, W}` | Same arguments as `conv2d` |
| `nn::sequential<T, Layers...>` | — | Runs layers in order. `T` is taken from the first layer. Every layer must use the same `T` |
| `nn::residual<T, ...>` | — | `shortcut(x) + body(x)`. See [Residual](#residual) |
| `nn::rnn<T, B>`, `nn::lstm<T, B>`, `nn::gru<T, B>` | `{N, L, in}` → `{N, L, dirs·hidden}` | See [Recurrent layers](#recurrent-layers) |
| `nn::transformer_encoder(_layer)<T, B>` | `{N, L, E}` | See [Transformer](#transformer) |
| `nn::transformer_decoder(_layer)<T, B>` | `{N, L, E}`, memory `{N, S, E}` | Two inputs, so not usable in `sequential` |

`sequential` exposes `forward`, `num_parameters()`, `layer<I>()`, `parameters()`, `train()` and `eval()`.

### conv1d

`nn::conv1d<T>` is `nn::conv_layer<1, T>`, the same layer as `conv2d` and `conv3d` with one spatial dimension:

```cpp
nn::conv1d<float> c(2, 8, 3, /*stride=*/1, /*padding=*/1);
auto y = c(x);   // x {2, L} -> y {8, L}, or x {N, 2, L} -> y {N, 8, L}
```

- Output length: `L_out = (L + 2·padding - dilation · (kernel - 1) - 1) / stride + 1`.
- Weight `{out, in / groups, kernel}`, bias `{out}`.
- The forward pass calls `cognitive::conv1d` on the whole batch, so it runs on oneDNN, BLAS or the native kernel like any convolution (see [Convolution functions](#convolution-functions)).

### conv2d and conv3d

```cpp
nn::conv2d<float> c(3, 16, 3, /*stride=*/2, /*padding=*/1);          // the same value in every dimension
nn::conv2d<float> d(16, 32, {3, 5}, {1, 2}, {1, 2});                 // one value per dimension {height, width}
nn::conv2d<float> e(32, 32, 3, 1, 1, /*dilation=*/1, /*groups=*/32); // depthwise
auto y = c(x);   // x {N, 3, H, W} -> y {N, 16, H_out, W_out}; x {3, H, W} works too
```

- Weight `{out, in / groups, kernel...}`, bias `{out}`: exactly what the core `conv2d` / `conv3d` take. `nn::conv2d<T>` and `nn::conv3d<T>` are aliases of `nn::conv_layer<2, T>` and `nn::conv_layer<3, T>` (`conv_nd.hpp`).
- Weights start as `randn / sqrt(fan_in)`, with `fan_in = in / groups · kernel volume`; the bias starts at zero.
- They work batch first. To train them with the trainer, give it `batch_layout::batch_first` and put `nn::flatten` and a batch-first `nn::linear` after them (see [Convolution with the trainer](#convolution-with-the-trainer)).

### Convolution backend

The second template argument of the convolution layers is a backend selector, the same ones as the core ops use (`cognitive::conv2d<backend::onednn>(x, w, b)`):

```cpp
namespace backend = cognitive::backend;
nn::conv2d<float> a(3, 16, 3);                     // backend::automatic (the default): oneDNN, then BLAS, then native
nn::conv2d<float, backend::native> b(3, 16, 3);    // always the built-in kernels
nn::conv2d<float, backend::blas>   c(3, 16, 3);    // im2col + gemm (float, double)
nn::conv2d<float, backend::onednn> d(3, 16, 3);    // oneDNN (float)
```

The selector applies to the forward pass and to both gradients. A named backend is strict: when it is not compiled in, or cannot take the call, the layer reports an error instead of running somewhere else (`eigen` and `lapack` have no convolution). `nn::conv_layer<D, T, B>` is the class, and `backend_type` names its selector. `backend::last_used()` tells which backend ran.

### Convolution with the trainer

```cpp
using nn::batch_layout;
nn::sequential model{nn::conv2d<float>(1, 4, 3), nn::relu<float>{}, nn::flatten<float>{},
                     nn::linear<float>(4 * 6 * 6, 2, batch_layout::batch_first), nn::softmax<float>(-1)};
auto loss = [](const tensor<float>& p, const tensor<float>& t) {
    return loss::categorical_cross_entropy(p, t);          // classes are the last dimension
};
nn::trainer trainer(model, loss, opt, batch_layout::batch_first);
// samples: input {1, 8, 8} (no batch dimension), target {2}
```

## Convolution functions

`conv1d`, `conv2d` and `conv3d` are functions of this module (`#include <cognitive_learn/functional/convolution.hpp>`, `-DCOGNITIVE_USE_LEARN=ON`). They are operations with stride, zero padding, dilation, groups, an optional bias, and autograd for the input, the weight and the bias. Like the deep-learning libraries, "convolution" is cross-correlation: the kernel is not flipped.

```cpp
#include <cognitive_learn/functional/convolution.hpp>
using namespace cognitive;

auto x = tensor<float>::randn({8, 3, 32, 32});          // {N, C_in, H, W}; {C_in, H, W} works too
auto w = tensor<float>::randn({16, 3, 3, 3});           // {C_out, C_in / groups, KH, KW}
auto b = tensor<float>::zeros({16});                    // {C_out}, optional

auto y = conv2d(x, w);                                              // {8, 16, 30, 30}
auto z = conv2d(x, w, b, {.stride = {2, 2}, .padding = {1, 1}});    // {8, 16, 16, 16}
auto d = conv2d(x, w, {.dilation = {2, 2}});                        // options without a bias
auto o = conv2d<backend::onednn>(x, w, b);                          // a named backend (strict)
```

The options are `conv_options<D>` (`conv1d_options`, `conv2d_options`, `conv3d_options`): `stride`, `padding` and `dilation` hold one value per spatial dimension, `groups` is one number (`groups == C_in == C_out` is a depthwise convolution). The output extent is `(in + 2·padding − dilation·(kernel − 1) − 1) / stride + 1`. Wrong ranks, channel counts, groups, stride or dilation below 1, and a padded input smaller than the dilated kernel are reported with codes 420–426.

Backend selection works as for `matmul`, for the forward pass and for both gradients:

| Selector | Convolution |
|---|---|
| `backend::automatic` | oneDNN for `float`, then BLAS for `float` and `double` (each only when compiled in, enabled and the problem has at least `backend::onednn_min_conv_work` / `backend::blas_min_conv_work` multiply-adds), then native |
| `backend::native` | Direct kernels, parallel over output channels; any element type with `+` and `*` |
| `backend::blas` | im2col + one `gemm` per sample and group (`float`, `double`); needs memory for the unfolded input |
| `backend::onednn` | oneDNN convolution with its preferred memory format (`float`); primitives are cached per thread and shape |
| `backend::eigen`, `backend::lapack` | Report an error: they have no convolution |

`backend::enable_onednn(false)` and `backend::enable_blas(false)` steer `automatic` at run time, and `backend::last_used()` tells which backend ran. The gradients are plain tensors: the backward pass of a convolution is not itself differentiable.

The module is laid out like this:

```text
include/cognitive_learn/
  functional/           public operations; *_plan.hpp holds options and shape rules
  kernel/{impl,native,blas,onednn,dispatch}/
  activation/  data/  nn/  loss/  optimizer/  text/
```

## Functional

`cognitive_learn/functional/` is the plain-function form of the layers: no object, no hidden state, everything passed in.

```cpp
#include <cognitive_learn/functional/functional.hpp>
namespace F = cognitive::learn::functional;

auto e = F::embedding(ids, table);                          // ids {N, L} -> {N, L, dim}; F::embedding(ids, table, padding_idx)
auto d = F::dropout(x, 0.3, /*training=*/true);
auto n = F::layer_norm(x, {16}, gamma, beta, 1e-5);         // the last dimensions; F::layer_norm(x, {16}) has no scale or shift
auto b = F::batch_norm(x, running_mean, running_var, gamma, beta, /*training=*/true, 0.1, 1e-5, /*channel_dim=*/1);
auto f = F::flatten(x, 1);
auto c = F::conv2d(x, kernel, bias, /*stride=*/2, /*padding=*/1);   // x {N, C, H, W}; also conv1d and conv3d
```

| Function | Notes |
|---|---|
| `embedding(ids, weight, padding_idx = none)` | `ids` is a tensor of any number type holding whole numbers. An id outside `[0, rows)` is an error. Only `weight` has a gradient; rows read several times add up |
| `dropout(x, p = 0.5, training = true)` | Returns `x` itself when not training or `p == 0`. The mask comes from the library random engine (`cognitive::random::seed`) |
| `layer_norm(x, normalized_shape, [weight, bias,] eps = 1e-5)` | Biased variance; `weight` and `bias` have the shape `normalized_shape` |
| `batch_norm(x, running_mean, running_var, [weight, bias,] training, momentum = 0.1, eps = 1e-5, channel_dim = 1)` | Training updates the running statistics in place (unbiased variance for the running one) and needs more than one value per channel. Evaluation reads them |
| `flatten(x, start_dim = 0, end_dim = -1)` | Like `x.flatten(...)` |
| `conv1d`, `conv2d`, `conv3d` `(x, weight, [bias,] stride = 1, padding = 0, dilation = 1, groups = 1)` | `stride`, `padding` and `dilation` are one number used in every spatial dimension. For one value per dimension pass a `conv_options<D>` instead: `conv2d(x, weight, bias, {.stride = {2, 1}, .padding = {1, 0}})`. The first template argument names a backend (`conv2d<backend::native>(...)`, strict, `automatic` by default). Same shapes, errors (420–426) and gradients as the core `cognitive::conv2d` |

`functional.hpp` also repeats the activations (`F::relu`, `F::gelu`, `F::sigmoid`, `F::tanh`, `F::softmax`). Each header compiles on its own, for example `<cognitive_learn/functional/layer_norm.hpp>`.

## Activations

Plain functions, in `cognitive_learn/activation/`:

- `activation::relu(x)`, `activation::sigmoid(x)`, `activation::tanh(x)`, `activation::gelu(x)`
- `activation::softmax(x, dim = -1)`

The layers in the table above are these functions wrapped as modules.

## Pooling, attention and positions

Each has a `functional::` form and an `nn::` layer. Attention and position layers are batch first, `{N, length, width}`.

| Name | Notes |
|---|---|
| `max_pool1d/2d/3d`, `avg_pool1d/2d/3d` | kernel, stride (0 = kernel), padding, `ceil_mode`, `dilation` (max only); backends `native`, `onednn` |
| `global_avg_pool` | `{N, C, spatial...}` to `{N, C}` |
| `scaled_dot_product_attention` | causal, additive mask, dropout; backend selector |
| `self_attention`, `cross_attention` | the functions have no projections, the layers do |
| `multi_head_attention` | optional rotary embedding |
| `positional_encoding`, `rotary_embedding` | sinusoidal (added) and RoPE (rotated) |

## Transposed and pointwise convolution

| Name | Weight |
|---|---|
| `transposed_conv1d/2d/3d` | `{C_in, C_out / groups, kernel...}` |
| `pointwise_conv1d/2d/3d` | `{C_out, C_in}` |

## Residual

```cpp
#include <cognitive_learn/nn/containers/residual.hpp>

nn::residual block{nn::linear<float>(16, 16), nn::relu<float>{}};               // x + body(x)
nn::residual down{nn::shortcut{nn::linear<float>(16, 32)},                      // shortcut(x) + body(x)
                  nn::linear<float>(16, 32), nn::relu<float>{}};
```

The body runs like `nn::sequential`. Both branches must give the same shape: there is no broadcasting (error 1052).
`train()` / `eval()` reach both. It nests inside `sequential` and other containers. Parameters are listed body first,
then the shortcut.

## Recurrent layers

```cpp
nn::lstm<float> l(16, 32, {.num_layers = 2, .bidirectional = true, .dropout = 0.1});
auto y = l(x);                                   // {N, L, 16} -> {N, L, 64}
auto s = l.run(x);                               // s.output, s.hidden, s.cell
auto t = l.run(x, s.hidden, s.cell);             // from a given state

std::vector<F::rnn_weights<float>> w{{w_ih, w_hh, b_ih, b_hh}};     // one entry per layer and direction
auto r = F::gru(x, w);                           // r.output, r.hidden; F::gru(x, h0, w)
auto q = F::rnn<backend::onednn>(x, w, {.nonlinearity = F::nonlinearity::relu});
```

| | |
|---|---|
| Input | `{N, L, input}` (`batch_first`, the default), `{L, N, input}` with `batch_first = false`, or `{L, input}` |
| States | `{layers·directions, N, hidden}`, zero when omitted |
| Weights | `weight_ih {gates·hidden, input}`, `weight_hh {gates·hidden, hidden}`, optional biases `{gates·hidden}`; gates: rnn 1, lstm 4 (i, f, g, o), gru 3 (r, z, n). The same layout and equations as PyTorch |
| Initialisation (layers) | uniform in `±1/sqrt(hidden)` |
| Dropout | on the output of every layer but the last, in training mode |

**Backend dispatch.** The template argument selects the kernel, as for convolution:

| Selector | Runs on |
|---|---|
| `backend::automatic` (default) | oneDNN for `float` when compiled in, enabled and the layer has at least `backend::onednn_min_rnn_work` multiply-adds, else native |
| `backend::native` | the built-in kernels (`float`, `double`, `long double`) |
| `backend::onednn` | oneDNN, strict (`float`) |
| `blas`, `eigen`, `lapack` | an error: they have no recurrent kernel |

The backward pass runs on the kernel that ran the forward pass. When oneDNN has no gradient for the sizes, the native
kernel computes it and an info message says so. Gradients of recurrent layers are not differentiable themselves.

The core op behind them, one layer in one direction, is `cognitive::rnn_layer` (`cognitive_learn/functional/rnn_layer.hpp`).

## Transformer

```cpp
nn::transformer_encoder<float> enc(6, 64, 256, {.num_heads = 8});        // layers, width, feed-forward width
nn::transformer_decoder<float> dec(6, 64, 256, {{.num_heads = 8}});
auto memory = enc(src);                          // {N, S, 64}
auto out = dec(target, memory);                  // {N, L, 64}

auto y = F::transformer_encoder_layer(x, weights, {.num_heads = 8});     // weights owned by the caller
auto z = F::transformer_decoder(target, memory, layer_weights, {{.num_heads = 8}});
```

| Option | Default | Meaning |
|---|---|---|
| `num_heads` | 1 | must divide the width |
| `dropout` | 0 | on attention weights and every sub-layer output |
| `norm_first` | false | pre-norm; the stacks then add a final layer norm |
| `activation` | relu | or `gelu`, in the feed-forward block |
| `rotary` | false | RoPE in the self-attention |
| `causal` | false | causal encoder self-attention |
| `causal_target` | true | causal decoder self-attention |

The decoder options derive from the encoder ones, hence the extra braces: `{{.num_heads = 8}, false}` also turns
`causal_target` off. Masks are added to the attention scores (0 keeps, `-inf` removes). The backend argument is the
one of attention.

## Unfold and fold

Functional only.

```cpp
auto c = F::unfold(x, 3, /*stride=*/2, /*padding=*/1);        // {N, C, H, W} -> {N, C·9, L}
auto y = F::fold(c, {H, W}, 3, 2, 1);                         // {N, C·9, L} -> {N, C, H, W}, overlaps added
auto d = F::unfold(x, {.kernel = {2, 3}, .dilation = {1, 2}});
auto e = F::unfold_nd<1>(signal, {.kernel = {3}});            // 1, 2 or 3 (or more) spatial dimensions
```

The argument order after the kernel is `stride`, `padding`, `dilation`, like the other functions of this module (PyTorch
takes `dilation` first). `fold` is the adjoint of `unfold`, not its inverse. Both have autograd.

## Data

Everything about training data is in `cognitive_learn/data/` (include `data/data.hpp` for all of it), namespace `cognitive::learn::data`.

```cpp
data::sample<float> one{input, target};                    // one example
auto batch = data::make_batch(samples);                    // data::mini_batch, columns layout
auto rows = data::make_batch(samples, data::batch_layout::batch_first);
```

The older names `nn::sample`, `nn::mini_batch` and `nn::batch_layout` still work.

## Losses

Plain functions, in `cognitive_learn/loss/`. Each takes `(prediction, target, reduction = reduction::mean)`.

| Function | Use |
|---|---|
| `loss::mse` | regression |
| `loss::mae` | regression, less sensitive to outliers |
| `loss::huber(p, t, how, delta = 1)` | regression, quadratic near zero, linear far from it |
| `loss::sparse_categorical_cross_entropy_with_logits(z, indices, how, dim = -1)` | several classes, raw scores and class indices |
| `loss::binary_cross_entropy` | two classes, probabilities as input |
| `loss::binary_cross_entropy_with_logits` | two classes, raw scores as input |
| `loss::categorical_cross_entropy(p, t, how, dim = -1)` | several classes, probabilities as input |
| `loss::categorical_cross_entropy_with_logits(z, t, how, dim = -1)` | several classes, raw scores as input |

| `loss::l1` | another name for `mae` |
| `loss::nll(log_probs, indices, how, dim = -1)` | several classes, log-probabilities and class indices |
| `loss::kl_divergence(p, t, how, dim = -1)` | match a target distribution, probabilities as input |
| `loss::kl_divergence_with_logits(z, t, how, dim = -1)` | match a target distribution, raw scores as input |
| `loss::cosine_embedding(x1, x2, y, how, margin = 0, dim = -1)` | pairs of embeddings, `y` is 1 or -1 |
| `loss::contrastive(x1, x2, y, how, margin = 1, dim = -1)` | pairs of embeddings, `y` is 1 (similar) or 0 |

The pairwise losses take three tensors, so they are used in your own training loop, not as the loss of `nn::trainer`.

`reduction` is `mean` (average over elements), `sum` (total) or `none` (one value per element).

The `dim` argument of the categorical losses names the class dimension. It defaults to `-1`, which is right for `{n, classes}`. For the layout used here, `{classes, n}`, pass `0`.

## Optimisers

Each optimiser registers parameters with `add_param`, and `step()` updates them from their gradients. `zero_grad()` clears the gradients.

| Optimiser | Config | Notes |
|---|---|---|
| `optimizer::sgd<T>` | `sgd_config{learning_rate, momentum, weight_decay, nesterov}` | Momentum keeps one velocity per parameter |
| `optimizer::adam<T>` | `adam_config{learning_rate, beta1, beta2, eps, weight_decay}` | `weight_decay` above zero gives AdamW (decoupled decay) |
| `optimizer::rmsprop<T>` | `rmsprop_config{learning_rate, alpha, eps, weight_decay}` | `weight_decay` is an L2 penalty on the gradient |

`set_grad_clip_norm(max_norm)` or `set_grad_clip_value(limit)` turns on gradient clipping inside `step()`, also when the trainer calls it.

The learning rate must be finite and greater than zero, otherwise the constructor reports `learning_rate_invalid`.

### Saving and loading an optimiser

Every optimiser has `save` and `load`, so training can stop and resume exactly where it stopped:

```cpp
opt.save("adam");                       // writes adam.copt

optimizer::adam<float> resumed(optimizer::adam_config<float>{});
resumed.add_param(w);                   // the same parameters, in the same order
resumed.add_param(b);
resumed.load("adam");                   // hyperparameters and state come back; "adam.copt" works too

opt.save(stream);                       // any binary std::ostream / std::istream
auto info = optimizer::inspect_copt("adam");   // optimiser, element type, hyperparameters, parameter count
```

A `.copt` file is made like a `.cten` file: a magic number (`43 4F 50 54`, "COPT"), then metadata, then data. Besides the state tensors it records *which optimiser* it belongs to, and the hyperparameters:

| Part | Holds |
|---|---|
| Magic, version, flags | `COPT`, 1, 0 |
| Optimiser | `"sgd"`, `"adam"` or `"rmsprop"` |
| Element type | `"float32"`, `"float64"` |
| Hyperparameters | by name: `learning_rate`, `momentum`; `beta1`, `beta2`, `eps`, `weight_decay`; `alpha`, `eps` |
| Parameters | their number, then the state of each as named tensors (complete `.cten` records) |

The state tensors are `velocity` for `sgd` with momentum, `m`, `v`, `b1_pow` and `b2_pow` for `adam`, and `square_avg` for `rmsprop`. The parameters themselves are not in the file: they belong to the model (see the [core README](cognitive.md#save-and-load) for saving tensors).

- **Same kind.** Loading a file saved from another kind of optimiser, or from another element type, raises `std::invalid_argument`. So does a different number of parameters, or a state whose shape does not match the parameter (`io_optimizer`, `io_dtype`, `io_mismatch`).
- **The file wins.** The hyperparameters of the file replace those of the optimiser, so a fresh optimiser built with any config resumes with the saved one.
- **All or nothing.** The file is read and checked first. When it does not fit, or is damaged or cut short (`std::runtime_error`), the optimiser keeps its hyperparameters and state.
- **Positions, not names.** The state is matched to the parameters by the order of `add_param`. Add them in the same order as when saving.
- **Your own optimiser.** Derive from `optimizer_base` as before and add `kind`, `visit_config`, `export_state` and `import_state` (described in `optimizer_base.hpp`).

## The trainer

`nn::trainer(model, loss, optimizer)` runs the training loop. The model, loss and optimiser are checked by
concepts (`trainable_model`, `loss_function`, `optimizer_like`), so you can pass any type that fits.

The concepts are public, in `<cognitive_learn/nn/concepts.hpp>` (`trainer.hpp` includes it). Use them to
constrain your own training loop or to check your own types:

```cpp
static_assert(nn::loss_function<my_loss, float>);

template<nn::trainable_model<float> Model>
void freeze_report(Model& model);
```

| Method | Does |
|---|---|
| `update(mini_batch)` | One step: zero gradients, forward, loss, backward, optimiser step. Returns the loss |
| `fit(data, epochs, batch_size, rng)` | Shuffles the data each epoch, trains in batches. Returns the average loss of each epoch |
| `predict(input)` | The class with the largest output for one input: `{features, 1}` (`columns`) or `{features...}` without a batch dimension (`batch_first`) |
| `evaluate(data, batch_size)` | Returns `metrics{loss, accuracy}` without recording gradients |
| `batch(data, order, begin, end)` | Stacks samples into a `mini_batch`: as columns, or along a new first dimension for `batch_first` |
| `layout()` | The `batch_layout` given to the constructor |

Data is `std::vector<nn::sample<T>>`, where `sample` holds `input` and `target`. With `columns` they are `{features, 1}` and `{classes, 1}`. With `batch_first` they are `{features...}` and `{classes}`, and every sample must have the shape of the first one in its batch.

## Text

`cognitive_learn/text/` turns text into tensors of ids and back.

```cpp
#include <cognitive_learn/text/tokenizer.hpp>

using cognitive::learn::text::tokenizer;

tokenizer<> tok;                            // default engine: pieces are characters
tok.fit("hello world");                     // learn the vocabulary
auto ids = tok.encode<float>("hello");      // tensor<float> of ids
std::string text = tok.decode(ids);         // "hello"
```

- `tokenizer<Engine>` takes the engine as a template argument. The default is `engine::default_engine`.
- `default_engine` splits text into pieces by `piece_unit::character` (the default) or `piece_unit::word`, set through its `by` option.
- `encode<T>` returns ids in element type `T`. If the vocabulary is too large for `T` to hold each id exactly, it reports `text_id_overflow`.
- `decode` rounds values that are not whole numbers to the nearest id and logs a warning. Pass `id_rounding::reject` to refuse them instead.
- `engine::bpe_engine` (byte-pair encoding) is in `text/engine/`. It has less documentation than the default engine.

## OpenCL

Configure with `-DCOGNITIVE_USE_LEARN=ON -DCOGNITIVE_USE_OPENCL=ON`. Layers and optimisers take the device as their last template argument (CPU by default). `sequential`, `residual` and the trainer take it from the layers.

```cpp
constexpr auto gpu = cognitive::device::kind::opencl;

nn::sequential model{nn::linear<float, gpu>(2, 8), nn::relu<float, gpu>{}, nn::linear<float, gpu>(8, 2)};
optimizer::sgd<float, gpu> opt(optimizer::sgd_config<float>{0.1f});
auto loss = [](const auto& p, const auto& t) { return cognitive::learn::loss::mse(p, t); };
nn::trainer trainer(model, loss, opt);
```

- Layers with a backend argument need it written before the device: `nn::conv2d<float, backend::automatic, gpu>`. OpenCL convolution, pooling and recurrent layers support `backend::automatic` only.
- Samples stay on the host. The trainer copies each mini-batch to the device.
- Initial weights are made on the host, so a seed gives the same weights on both devices. `dropout` masks differ.
- Every layer of a model, and its optimiser, must use the same device.
- A custom layer for the device derives from `nn::module<Derived, T, gpu>`.
- There is no function that moves a whole model between devices.

## Tests

Learn tests are in `tests_learn/` and are built with `COGNITIVE_BUILD_LEARN_TESTS` (on by default at the top level, when learn is enabled). Run them with:

```bash
ctest --test-dir build/Release --output-on-failure -R "learn|optimizer|nn_"
```

| Test | Covers |
|---|---|
| `learn_activation` | activation functions |
| `learn_text` | tokenizer and engines |
| `learn_loss` | loss functions and reductions |
| `optimizer` | update rules of SGD, Adam and RMSprop |
| `optimizer_io` | `.copt` files: exact bytes, resuming training for every optimiser, hyperparameters, files and streams, an optimiser of another kind, damaged input |
| `nn_layers` | linear layer (both layouts), `flatten` and activation layers |
| `nn_trainer` | training loop, evaluation, prediction, both layouts, a convolution model through the trainer |
| `nn_conv1d` | `nn::conv1d` output against a reference implementation (stride, padding, batch), gradients, and invalid arguments |
| `nn_conv_nd` | conv2d / conv3d layers: shapes, parity with the core ops, gradients, per-dimension options, groups, invalid arguments |
| `learn_sequence` | rnn / lstm / gru (values, gradients, native against oneDNN, layers), residual, transformer, unfold / fold |
| `learn_functional` | `functional::embedding`, `dropout`, `layer_norm`, `batch_norm`, `flatten`, `conv1d`, `conv2d`, `conv3d`: values, gradients against finite differences, modes, invalid arguments |
| `nn_new_layers` | `nn::flatten`, `embedding`, `dropout`, `layer_norm`, `batch_norm`, the convolution backend selector, train / eval modes in `sequential` and the trainer |

## Limitations

- **Experimental.** Interfaces may change between versions.
- **Layout is not checked.** The layers and the trainer of one model must use the same `batch_layout`; a mismatch shows up as a shape error or a wrong result.
- **No model saving yet.** Optimisers have `save` and `load` (`.copt`). Models have no `state_dict` yet: a single tensor can be saved with `cognitive::save` (see the [core README](cognitive.md#save-and-load)), for example each entry of `model.parameters()`, but the file does not record which layer it belongs to.
- **Modes need `nn::module`.** `train()` / `eval()` reach layers that derive from `nn::module` (or have `train(bool)`). A custom layer without them stays in whatever mode it implements itself.
- **Batch norm needs a real batch.** In training mode it needs more than one value per channel, so `trainer::update` with a batch of one sample reports an error.
- **Tested environments.** The tests pass in the development environment. They have not been run on every platform.
