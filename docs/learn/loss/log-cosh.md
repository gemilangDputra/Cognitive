# Log-Cosh Loss

## Overview

A smooth loss similar to Huber.

## Definition

`e = log(cosh(p - t))`, computed in an overflow-safe form. Gradient: `tanh(p - t)`.

## Syntax

```cpp
// namespace cognitive::learn::loss
template<typename T, device::kind D = device::kind::cpu>
tensor<T, D> log_cosh(const tensor<T, D>& prediction, const tensor<T, D>& target,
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
#include <cognitive_learn/loss/log_cosh.hpp>

namespace loss = cognitive::learn::loss;

cognitive::tensor<float> p({0.2f, 0.7f}, cognitive::autograd::requires_grad);
cognitive::tensor<float> t({0.f, 1.f});
auto value = loss::log_cosh(p, t);
value.backward();
```

## See also

[Losses](index.md), [Optimizers](../optimizer/index.md)
