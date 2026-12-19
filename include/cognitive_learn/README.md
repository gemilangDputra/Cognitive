# Cognitive Learn

Neural networks, losses, optimisers and text tokenisation on top of Cognitive's tensor and autograd.
Everything here is built from the tensor API: a layer is a function of tensors, and the backward pass is
the autograd engine's job, so no layer writes its own gradient.

> **Status: experimental.** The module works and is tested in the development environment, but its API may
> still change, and it has not yet been verified on every platform. Use it for experiments and learning.

- [Requirements and build](#requirements-and-build)
- [Quick start](#quick-start)
- [Concepts](#concepts)
- [Layers and containers](#layers-and-containers)
- [Activations](#activations)
- [Losses](#losses)
- [Optimisers](#optimisers)
- [The trainer](#the-trainer)
- [Text](#text)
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

## Quick start

This program trains a small network to tell five clusters apart. The clusters sit on a line, one per class:

```cpp
#include <cognitive_learn/nn/containers/sequential.hpp>
#include <cognitive_learn/nn/layers/linear.hpp>
#include <cognitive_learn/nn/layers/relu.hpp>
#include <cognitive_learn/nn/layers/softmax.hpp>
#include <cognitive_learn/nn/trainer.hpp>
#include <cognitive_learn/optimizer/sgd.hpp>
#include <cognitive_learn/loss/categorical_cross_entropy.hpp>

#include <cstdio>
#include <random>
#include <vector>

using namespace cognitive;
using namespace cognitive::learn;

// Five clusters centred at -4, -2, 0, 2, 4. Input {1, 1}, one-hot target {5, 1}.
std::vector<nn::sample<float>> make_clusters(std::size_t per_class, float std_dev, unsigned seed) {
    std::mt19937 rng{seed};
    std::normal_distribution<float> noise(0.0f, std_dev);
    std::vector<nn::sample<float>> data;
    for (int c = 0; c < 5; ++c) {
        const float centre = -4.0f + 2.0f * static_cast<float>(c);
        for (std::size_t i = 0; i < per_class; ++i) {
            std::vector<float> x{centre + noise(rng)};
            std::vector<float> onehot(5, 0.0f);
            onehot[c] = 1.0f;
            data.push_back({tensor<float>::from_flat({1, 1}, x), tensor<float>::from_flat({5, 1}, onehot)});
        }
    }
    return data;
}

int main() {
    cognitive::random::seed(42);   // reproducible initial weights
    const auto train = make_clusters(200, 0.4f, 1);
    const auto test = make_clusters(50, 0.4f, 2);

    nn::sequential model{nn::linear<float>(1, 16), nn::relu<float>{},
                         nn::linear<float>(16, 5), nn::softmax<float>(0)};

    auto loss = [](const tensor<float>& p, const tensor<float>& t) {
        return loss::categorical_cross_entropy(p, t, loss::reduction::mean, 0);
    };
    optimizer::sgd<float> opt(optimizer::sgd_config<float>{0.1f, 0.9f});

    nn::trainer trainer(model, loss, opt);
    std::mt19937 rng{7};
    const auto losses = trainer.fit(train, 30, 16, rng);
    std::printf("loss: %.4f -> %.4f\n", losses.front(), losses.back());

    const auto m = trainer.evaluate(test, 16);
    std::printf("test loss %.4f, accuracy %.1f%%\n", m.loss, 100.0 * m.accuracy);
    std::printf("class of x = 1.5: %d\n", trainer.predict(tensor<float>::from_flat({1, 1}, std::vector<float>{1.5f})));
}
```

Output with these settings:

```text
loss: 0.5992 -> 0.0662
test loss 0.0287, accuracy 99.6%
class of x = 1.5: 3
```

The class is the index of the largest output, counted from 0. `x = 1.5` is closest to the centre 2, which is class 3.

**Reading the example:**

1. **Data.** Each sample is a pair of tensors. The input is `{features, 1}`, and the target is `{classes, 1}`, one-hot.
2. **Model.** `sequential` runs the layers in order. The network has one input feature, a hidden layer of 16 units, and five outputs. `softmax(0)` turns the five outputs into probabilities that sum to 1 for each sample.
3. **Loss.** The loss gets the probabilities and the target. `0` is the dimension that holds the classes.
4. **Optimiser.** SGD with learning rate 0.1 and momentum 0.9.
5. **Trainer.** It registers the model's parameters with the optimiser, then runs training, evaluation and prediction.

## Concepts

**Layout.** `nn::batch_layout` says where the batch dimension sits.

| Layout | One sample | A batch | Class dimension |
|---|---|---|---|
| `columns` (default) | `{features, 1}` | `{features, n}` | 0 |
| `batch_first` | `{features...}` | `{n, features...}` | last (-1) |

`nn::linear` and `nn::trainer` take the layout as their last constructor argument, and the convolution layers always work batch first. Every layer and the trainer of one model must use the same value. The losses and `softmax` take the class dimension explicitly. See `nn/layout.hpp`.

**Modules.** A module is a type with `forward(const tensor<T>&)` and `collect_parameters(...)`. Anything that meets that contract works in `sequential` and the trainer, and no base class is required.

**Autograd.** Layers only describe the forward computation. `loss.backward()` fills in the gradients of every parameter with `requires_grad`, and the optimiser's `step()` uses them. See the [core autograd section](../../README.md#autograd).

**Errors.** Problems are reported through the core log system with a stable code (1001–1028 for this module; the convolution layers also report the core codes 420–426). A message has the form `Cognitive Error in <place>() due to ...`.

## Layers and containers

| Name | Shape | Notes |
|---|---|---|
| `nn::linear<T>(in, out, layout = columns)` | `{in, n}` → `{out, n}`; with `batch_first`, `{n, in}` → `{n, out}` | Weight `{out, in}`, bias `{out, 1}` (`columns`) or `{out}` (`batch_first`). Initialised with `randn / sqrt(in)` |
| `nn::flatten<T>` | `{n, ...}` → `{n, ...}` merged | `{N, C, H, W}` → `{N, C·H·W}`, to go from a convolution to `linear` |
| `nn::relu<T>`, `nn::sigmoid<T>`, `nn::tanh<T>`, `nn::gelu<T>` | any | Stateless wrappers over the activations |
| `nn::softmax<T>(dim = -1)` | any | Use `dim = 0` for `{classes, n}` |
| `nn::conv1d<T>(in, out, kernel, stride = 1, padding = 0, dilation = 1, groups = 1)` | `{C, L}` or `{N, C, L}` | See [conv1d](#conv1d) |
| `nn::conv2d<T>(in, out, kernel, stride = 1, padding = 0, dilation = 1, groups = 1)` | `{C, H, W}` or `{N, C, H, W}` | See [conv2d and conv3d](#conv2d-and-conv3d) |
| `nn::conv3d<T>(...)` | `{C, D, H, W}` or `{N, C, D, H, W}` | Same arguments as `conv2d` |
| `nn::sequential<T, Layers...>` | — | Runs layers in order. `T` is taken from the first layer. Every layer must use the same `T` |

`sequential` exposes `forward`, `num_parameters()`, `layer<I>()` and `parameters()`.

### conv1d

`nn::conv1d<T>` is `nn::conv_layer<1, T>`, the same layer as `conv2d` and `conv3d` with one spatial dimension:

```cpp
nn::conv1d<float> c(2, 8, 3, /*stride=*/1, /*padding=*/1);
auto y = c(x);   // x {2, L} -> y {8, L}, or x {N, 2, L} -> y {N, 8, L}
```

- Output length: `L_out = (L + 2·padding - dilation · (kernel - 1) - 1) / stride + 1`.
- Weight `{out, in / groups, kernel}`, bias `{out}`.
- The forward pass calls the core `cognitive::conv1d` on the whole batch, so it runs on oneDNN, BLAS or the native kernel like any convolution (see the [core README](../../README.md#convolution)).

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

## Activations

Plain functions, in `cognitive_learn/activation/`:

- `activation::relu(x)`, `activation::sigmoid(x)`, `activation::tanh(x)`, `activation::gelu(x)`
- `activation::softmax(x, dim = -1)`

The layers in the table above are these functions wrapped as modules.

## Losses

Plain functions, in `cognitive_learn/loss/`. Each takes `(prediction, target, reduction = reduction::mean)`.

| Function | Use |
|---|---|
| `loss::mse` | regression |
| `loss::mae` | regression, less sensitive to outliers |
| `loss::binary_cross_entropy` | two classes, probabilities as input |
| `loss::binary_cross_entropy_with_logits` | two classes, raw scores as input |
| `loss::categorical_cross_entropy(p, t, how, dim = -1)` | several classes, probabilities as input |
| `loss::categorical_cross_entropy_with_logits(z, t, how, dim = -1)` | several classes, raw scores as input |

`reduction` is `mean` (average over elements), `sum` (total) or `none` (one value per element).

The `dim` argument of the categorical losses names the class dimension. It defaults to `-1`, which is right for `{n, classes}`. For the layout used here, `{classes, n}`, pass `0`.

## Optimisers

Each optimiser registers parameters with `add_param`, and `step()` updates them from their gradients. `zero_grad()` clears the gradients.

| Optimiser | Config | Notes |
|---|---|---|
| `optimizer::sgd<T>` | `sgd_config{learning_rate, momentum}` | Momentum keeps one velocity per parameter |
| `optimizer::adam<T>` | `adam_config{learning_rate, beta1, beta2, eps, weight_decay}` | `weight_decay` above zero gives AdamW (decoupled decay) |
| `optimizer::rmsprop<T>` | `rmsprop_config{learning_rate, alpha, eps}` | |

The learning rate must be finite and greater than zero, otherwise the constructor reports `learning_rate_invalid`.

## The trainer

`nn::trainer(model, loss, optimizer)` runs the training loop. The model, loss and optimiser are checked by
concepts (`trainable_model`, `loss_function`, `optimizer_like`), so you can pass any type that fits.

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
| `nn_layers` | linear layer (both layouts), `flatten` and activation layers |
| `nn_trainer` | training loop, evaluation, prediction, both layouts, a convolution model through the trainer |
| `nn_conv1d` | `nn::conv1d` output against a reference implementation (stride, padding, batch), gradients, and invalid arguments |
| `nn_conv_nd` | conv2d / conv3d layers: shapes, parity with the core ops, gradients, per-dimension options, groups, invalid arguments |

## Limitations

- **Experimental.** Interfaces may change between versions.
- **Layout is not checked.** The layers and the trainer of one model must use the same `batch_layout`; a mismatch shows up as a shape error or a wrong result.
- **No state saving.** There is no `save`, `load` or `state_dict` for models or optimisers yet.
- **No training and evaluation modes.** Layers such as dropout are not included, so there is no mode switch.
- **Tested environments.** The tests pass in the development environment. They have not been run on every platform.
