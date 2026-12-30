# SGD

## Overview

Stochastic gradient descent with optional momentum.

## Definition

Without momentum: `p ← p - lr g`. With momentum: `v ← μ v + g`, `p ← p - lr v`.

## Syntax

```cpp
// namespace cognitive::learn::optimizer
template<typename T>
struct sgd_config {
    T learning_rate = T{0.01};
    T momentum = T{0};
    T weight_decay = T{0};
    bool nesterov = false;
};

template<typename T, device::kind D = device::kind::cpu>
class sgd;

explicit sgd(const sgd_config<T>& config);
void add_param(tensor<T, D>& param);
void step();
void zero_grad();
```

## Parameters

| Parameter | Type | Description |
|---|---|---|
| `learning_rate` | `T` | Step size, default 0.01 |
| `momentum` | `T` | Default 0 |
| `weight_decay` | `T` | L2 penalty added to the gradient, default 0 |
| `nesterov` | `bool` | Needs `momentum > 0` |

## Returns

`step()` updates the registered parameters in place.

## Example

```cpp
#include <cognitive_learn/optimizer/sgd.hpp>

namespace optim = cognitive::learn::optimizer;

cognitive::tensor<float> w({1.f, 2.f}, cognitive::autograd::requires_grad);
optim::sgd_config<float> config;
config.learning_rate = 0.05f;
optim::sgd<float> opt(config);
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
