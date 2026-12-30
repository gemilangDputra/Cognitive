# Huber Loss

## Overview

Quadratic for small errors, linear for large ones.

## Definition

With `d = p - t`: `e = 0.5 d²` if `|d| ≤ delta`, else `delta (|d| - 0.5 delta)`.

## Syntax

```cpp
// namespace cognitive::learn::loss
template<typename T, device::kind D = device::kind::cpu>
tensor<T, D> huber(const tensor<T, D>& prediction, const tensor<T, D>& target,
                   reduction how = reduction::mean, T delta = T{1});
```

## Parameters

| Parameter | Type | Description |
|---|---|---|
| `prediction` | `tensor<T, D>` | Predictions |
| `target` | `tensor<T, D>` | Targets, same shape |
| `how` | `reduction` | `mean` (default), `sum` or `none` |
| `delta` | `T` | Transition point, greater than 0 |

## Returns

A 0-d tensor for `mean` and `sum`; one value per element or sample for `none`.

## Example

```cpp
#include <cognitive_learn/loss/huber.hpp>

namespace loss = cognitive::learn::loss;

cognitive::tensor<float> p({0.2f, 0.7f}, cognitive::autograd::requires_grad);
cognitive::tensor<float> t({0.f, 1.f});
auto value = loss::huber(p, t);
value.backward();
```

## Notes

- Shapes must match.

## See also

[Losses](index.md), [Optimizers](../optimizer/index.md)
