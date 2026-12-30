# Sparse Categorical Cross-Entropy

## Overview

Cross-entropy from raw scores with class indices as targets.

## Definition

Same as categorical cross-entropy with one-hot targets.

## Syntax

```cpp
// namespace cognitive::learn::loss
template<typename T, typename I, device::kind D = device::kind::cpu>
tensor<T, D> sparse_categorical_cross_entropy_with_logits(const tensor<T, D>& logits, const tensor<I, D>& target,
    reduction how = reduction::mean, std::ptrdiff_t dim = -1);
```

## Parameters

| Parameter | Type | Description |
|---|---|---|
| `logits` | `tensor<T, D>` | Raw scores |
| `target` | `tensor<I, D>` | Whole-number class indices; shape of the input without `dim` |
| `how` | `reduction` | `mean` (default), `sum` or `none` |
| `dim` | `std::ptrdiff_t` | Class dimension; default `-1` |

## Returns

A 0-d tensor for `mean` and `sum`; one value per element or sample for `none`.

## Example

```cpp
#include <cognitive_learn/loss/sparse_categorical_cross_entropy.hpp>

namespace loss = cognitive::learn::loss;

cognitive::tensor<float> z({{2.f, 0.5f, 0.1f}}, cognitive::autograd::requires_grad);   // (1 sample, 3 classes)
cognitive::tensor<std::int64_t> t({0});
auto value = loss::sparse_categorical_cross_entropy_with_logits(z, t);
value.backward();
```

## See also

[Losses](index.md), [Optimizers](../optimizer/index.md)
