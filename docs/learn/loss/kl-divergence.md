# KL Divergence

## Overview

`KL(target || prediction)`.

## Definition

`e = Σ_k target_k (log target_k - log p_k)`; a zero target adds 0.

## Syntax

```cpp
// namespace cognitive::learn::loss
template<typename T, device::kind D = device::kind::cpu>
tensor<T, D> kl_divergence(const tensor<T, D>& prediction, const tensor<T, D>& target,
    reduction how = reduction::mean, std::ptrdiff_t dim = -1);
template<typename T, device::kind D = device::kind::cpu>
tensor<T, D> kl_divergence_with_logits(const tensor<T, D>& logits, const tensor<T, D>& target,
    reduction how = reduction::mean, std::ptrdiff_t dim = -1);
```

## Parameters

| Parameter | Type | Description |
|---|---|---|
| `prediction` / `logits` | `tensor<T, D>` | Probabilities, or raw scores |
| `target` | `tensor<T, D>` | Probabilities |
| `how` | `reduction` | `mean` (default), `sum` or `none` |
| `dim` | `std::ptrdiff_t` | Class dimension; default `-1` |

## Returns

A 0-d tensor for `mean` and `sum`; one value per element or sample for `none`.

## Example

```cpp
#include <cognitive_learn/loss/kl_divergence.hpp>

namespace loss = cognitive::learn::loss;

cognitive::tensor<float> z({{2.f, 0.5f, 0.1f}}, cognitive::autograd::requires_grad);   // (1 sample, 3 classes)
cognitive::tensor<float> t({{0.7f, 0.2f, 0.1f}});
auto value = loss::kl_divergence_with_logits(z, t);
value.backward();
```

## See also

[Losses](index.md), [Optimizers](../optimizer/index.md)
