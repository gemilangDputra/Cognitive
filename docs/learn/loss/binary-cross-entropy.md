# Binary Cross-Entropy

## Overview

Cross-entropy for targets in `[0, 1]`.

## Definition

`e = -(t log p + (1 - t) log(1 - p))`

## Syntax

```cpp
// namespace cognitive::learn::loss
template<backend::selector B = backend::automatic, typename T, device::kind D = device::kind::cpu>
tensor<T, D> binary_cross_entropy(const tensor<T, D>& prediction, const tensor<T, D>& target,
                                  reduction how = reduction::mean);
template<backend::selector B = backend::automatic, typename T, device::kind D = device::kind::cpu>
tensor<T, D> binary_cross_entropy_with_logits(const tensor<T, D>& logits, const tensor<T, D>& target,
                                              reduction how = reduction::mean);
```

## Parameters

| Parameter | Type | Description |
|---|---|---|
| `prediction` / `logits` | `tensor<T, D>` | Probabilities, or raw scores |
| `target` | `tensor<T, D>` | Targets, same shape |
| `how` | `reduction` | `mean` (default), `sum` or `none` |

## Returns

A 0-d tensor for `mean` and `sum`; one value per element or sample for `none`.

## Example

```cpp
#include <cognitive_learn/loss/binary_cross_entropy.hpp>

namespace loss = cognitive::learn::loss;

cognitive::tensor<float> p({0.2f, 0.7f}, cognitive::autograd::requires_grad);
cognitive::tensor<float> t({0.f, 1.f});
auto value = loss::binary_cross_entropy(p, t);
value.backward();
```

## Notes

- Probabilities are clipped to `[eps, 1 - eps]`.
- Prefer the `_with_logits` form for raw scores; it is numerically stable.

## See also

[Losses](index.md), [Optimizers](../optimizer/index.md)
