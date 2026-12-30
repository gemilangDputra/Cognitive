# Mean Squared Error

## Overview

Squared difference between prediction and target.

## Definition

`e_i = (p_i - t_i)²`

## Syntax

```cpp
// namespace cognitive::learn::loss
template<backend::selector B = backend::automatic, typename T, device::kind D = device::kind::cpu>
tensor<T, D> mse(const tensor<T, D>& prediction, const tensor<T, D>& target,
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
#include <cognitive_learn/loss/mse.hpp>

namespace loss = cognitive::learn::loss;

cognitive::tensor<float> p({0.2f, 0.7f}, cognitive::autograd::requires_grad);
cognitive::tensor<float> t({0.f, 1.f});
auto value = loss::mse(p, t);
value.backward();
```

## Notes

- Shapes must match; there is no broadcasting.

## See also

[Losses](index.md), [Optimizers](../optimizer/index.md)
