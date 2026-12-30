# Focal Loss

## Overview

Binary focal loss on logits; down-weights easy examples.

## Definition

With `m = (1 - 2t) z`: `e = α_t σ(m)^γ softplus(m)`, where `α_t` is `alpha` for `t = 1` and `1 - alpha` for `t = 0`.

## Syntax

```cpp
// namespace cognitive::learn::loss
template<typename T, device::kind D = device::kind::cpu>
tensor<T, D> focal(const tensor<T, D>& logits, const tensor<T, D>& target,
    reduction how = reduction::mean, T gamma = T{2}, T alpha = T{0.25});
```

## Parameters

| Parameter | Type | Description |
|---|---|---|
| `logits` | `tensor<T, D>` | Raw scores |
| `target` | `tensor<T, D>` | 0 or 1 |
| `how` | `reduction` | `mean` (default), `sum` or `none` |
| `gamma` | `T` | Focusing exponent, at least 0 |
| `alpha` | `T` | Weight of the positive class |

## Returns

A 0-d tensor for `mean` and `sum`; one value per element or sample for `none`.

## Example

```cpp
#include <cognitive_learn/loss/focal.hpp>

namespace loss = cognitive::learn::loss;

cognitive::tensor<float> p({0.2f, 0.7f}, cognitive::autograd::requires_grad);
cognitive::tensor<float> t({0.f, 1.f});
auto value = loss::focal(p, t);
value.backward();
```

## See also

[Losses](index.md), [Optimizers](../optimizer/index.md)
