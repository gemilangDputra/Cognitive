# Adam and AdamW

## Overview

Adaptive moment estimation. A nonzero `weight_decay` gives AdamW (decoupled decay).

## Definition

`m ← β1 m + (1-β1) g`, `v ← β2 v + (1-β2) g²`, then `p ← p - lr m̂ / (√v̂ + eps)` with bias correction.

## Syntax

```cpp
// namespace cognitive::learn::optimizer
template<typename T>
struct adam_config {
    T learning_rate = T{0.001};
    T beta1 = T{0.9};
    T beta2 = T{0.999};
    T eps = T{1e-8};
    T weight_decay = T{0};
};

template<typename T, device::kind D = device::kind::cpu>
class adam;

explicit adam(const adam_config<T>& config);
void add_param(tensor<T, D>& param);
void step();
void zero_grad();
```

## Parameters

| Parameter | Type | Description |
|---|---|---|
| `learning_rate` | `T` | Step size, default 0.001 |
| `beta1`, `beta2` | `T` | In `[0, 1)`, defaults 0.9 and 0.999 |
| `eps` | `T` | Default 1e-8 |
| `weight_decay` | `T` | Decoupled decay, default 0 |

## Returns

`step()` updates the registered parameters in place.

## Example

```cpp
#include <cognitive_learn/optimizer/adam.hpp>

namespace optim = cognitive::learn::optimizer;

cognitive::tensor<float> w({1.f, 2.f}, cognitive::autograd::requires_grad);
optim::adam_config<float> config;
config.learning_rate = 0.05f;
optim::adam<float> opt(config);
opt.add_param(w);

opt.zero_grad();
(w * w).sum().backward();
opt.step();

opt.save("state");   // state.copt
opt.load("state");
```

## Notes

- `weight_decay` is applied to the parameter directly, not through the gradient.
- Parameters are held by reference; keep them alive and do not move them.

## See also

[Optimizers](index.md), [Trainer](../nn/trainer.md)
