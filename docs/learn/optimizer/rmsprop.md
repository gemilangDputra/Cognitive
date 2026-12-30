# RMSprop

## Overview

Per-element step sizes from a moving average of squared gradients.

## Definition

`s ← α s + (1-α) g²`, `p ← p - lr g / (√s + eps)`.

## Syntax

```cpp
// namespace cognitive::learn::optimizer
template<typename T>
struct rmsprop_config {
    T learning_rate = T{0.01};
    T alpha = T{0.99};
    T eps = T{1e-8};
    T weight_decay = T{0};
};

template<typename T, device::kind D = device::kind::cpu>
class rmsprop;

explicit rmsprop(const rmsprop_config<T>& config);
void add_param(tensor<T, D>& param);
void step();
void zero_grad();
```

## Parameters

| Parameter | Type | Description |
|---|---|---|
| `learning_rate` | `T` | Step size, default 0.01 |
| `alpha` | `T` | In `[0, 1)`, default 0.99 |
| `eps` | `T` | Default 1e-8 |
| `weight_decay` | `T` | L2 penalty added to the gradient |

## Returns

`step()` updates the registered parameters in place.

## Example

```cpp
#include <cognitive_learn/optimizer/rmsprop.hpp>

namespace optim = cognitive::learn::optimizer;

cognitive::tensor<float> w({1.f, 2.f}, cognitive::autograd::requires_grad);
optim::rmsprop_config<float> config;
config.learning_rate = 0.05f;
optim::rmsprop<float> opt(config);
opt.add_param(w);

opt.zero_grad();
(w * w).sum().backward();
opt.step();

opt.save("state");   // state.copt
opt.load("state");
```

## Notes

- Parameters are held by reference; keep them alive and do not move them.

## See also

[Optimizers](index.md), [Trainer](../nn/trainer.md)
