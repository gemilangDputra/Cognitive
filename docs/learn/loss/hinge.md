# Hinge Loss

## Overview

Margin loss for binary classification.

## Definition

`e = max(0, 1 - t p)` with `t` equal to -1 or 1.

## Syntax

```cpp
// namespace cognitive::learn::loss
template<typename T, device::kind D = device::kind::cpu>
tensor<T, D> hinge(const tensor<T, D>& prediction, const tensor<T, D>& target,
                   reduction how = reduction::mean);
```

## Parameters

| Parameter | Type | Description |
|---|---|---|
| `prediction` | `tensor<T, D>` | Predictions |
| `target` | `tensor<T, D>` | Targets, same shape |
| `how` | `reduction` | `mean` (default), `sum` or `none` |

## Returns

A 0-d tensor for `mean` and `sum`; one value per element or sample for `none`.

## Example

```cpp
#include <cognitive_learn/loss/hinge.hpp>

namespace loss = cognitive::learn::loss;

cognitive::tensor<float> p({0.2f, 0.7f}, cognitive::autograd::requires_grad);
cognitive::tensor<float> t({-1.f, 1.f});
auto value = loss::hinge(p, t);
value.backward();
```

## Notes

- Targets are -1 or 1, not 0 or 1.

## See also

[Losses](index.md), [Optimizers](../optimizer/index.md)
