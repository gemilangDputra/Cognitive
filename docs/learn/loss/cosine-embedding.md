# Cosine Embedding Loss

## Overview

Loss on pairs of embeddings.

## Definition

Target 1: `1 - cos(x1, x2)`. Target -1: `max(0, cos(x1, x2) - margin)`. A zero vector has cosine 0.

## Syntax

```cpp
// namespace cognitive::learn::loss
template<typename T, device::kind D = device::kind::cpu>
tensor<T, D> cosine_embedding(const tensor<T, D>& x1, const tensor<T, D>& x2, const tensor<T, D>& target,
    reduction how = reduction::mean, T margin = T{0}, std::ptrdiff_t dim = -1);
```

## Parameters

| Parameter | Type | Description |
|---|---|---|
| `x1`, `x2` | `tensor<T, D>` | Embeddings, same shape |
| `target` | `tensor<T, D>` | Shape of `x1` without `dim` |
| `how` | `reduction` | `mean` (default), `sum` or `none` |
| `margin` | `T` | Separation margin |
| `dim` | `std::ptrdiff_t` | Class dimension; default `-1` |

## Returns

A 0-d tensor for `mean` and `sum`; one value per element or sample for `none`.

## Example

```cpp
#include <cognitive_learn/loss/cosine_embedding.hpp>

namespace loss = cognitive::learn::loss;

cognitive::tensor<float> a({{1.f, 0.f}}, cognitive::autograd::requires_grad);
cognitive::tensor<float> b({{0.f, 1.f}});
cognitive::tensor<float> t({-1.f});
auto value = loss::cosine_embedding(a, b, t);
value.backward();
```

## See also

[Losses](index.md), [Optimizers](../optimizer/index.md)
