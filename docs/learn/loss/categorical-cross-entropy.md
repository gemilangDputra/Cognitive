# Categorical Cross-Entropy

## Overview

Cross-entropy with a target distribution over classes (for example one-hot).

## Definition

`e = -Σ_k target_k log p_k` per sample.

## Syntax

```cpp
// namespace cognitive::learn::loss
template<typename T, device::kind D = device::kind::cpu>
tensor<T, D> categorical_cross_entropy(const tensor<T, D>& prediction, const tensor<T, D>& target,
    reduction how = reduction::mean, std::ptrdiff_t dim = -1);
template<typename T, device::kind D = device::kind::cpu>
tensor<T, D> categorical_cross_entropy_with_logits(const tensor<T, D>& logits, const tensor<T, D>& target,
    reduction how = reduction::mean, std::ptrdiff_t dim = -1);
```

## Parameters

| Parameter | Type | Description |
|---|---|---|
| `prediction` / `logits` | `tensor<T, D>` | Probabilities, or raw scores |
| `target` | `tensor<T, D>` | Same shape |
| `how` | `reduction` | `mean` (default), `sum` or `none` |
| `dim` | `std::ptrdiff_t` | Class dimension; default `-1` |

## Returns

A 0-d tensor for `mean` and `sum`; one value per element or sample for `none`.

## Example

```cpp
#include <cognitive_learn/loss/categorical_cross_entropy.hpp>

namespace loss = cognitive::learn::loss;

cognitive::tensor<float> z({{2.f, 0.5f, 0.1f}}, cognitive::autograd::requires_grad);   // (1 sample, 3 classes)
cognitive::tensor<float> t({{1.f, 0.f, 0.f}});
auto value = loss::categorical_cross_entropy_with_logits(z, t);
value.backward();
```

## Notes

- In the trainer's `columns` layout, pass `dim = 0`.
- Probabilities are clipped to `[1e-12, 1]`.
- These functions have no backend template argument.

## See also

[Losses](index.md), [Optimizers](../optimizer/index.md)
