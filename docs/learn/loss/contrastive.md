# Contrastive Loss

## Overview

Loss on pairs of embeddings.

## Definition

`d` is the Euclidean distance. Target 1 (similar): `d²`. Target 0: `max(0, margin - d)²`. Labels are the reverse of Hadsell et al. (2006), and there is no factor 1/2.

## Syntax

```cpp
// namespace cognitive::learn::loss
template<typename T, device::kind D = device::kind::cpu>
tensor<T, D> contrastive(const tensor<T, D>& x1, const tensor<T, D>& x2, const tensor<T, D>& target,
    reduction how = reduction::mean, T margin = T{1}, std::ptrdiff_t dim = -1);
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
#include <cognitive_learn/loss/contrastive.hpp>

namespace loss = cognitive::learn::loss;

cognitive::tensor<float> a({{1.f, 0.f}}, cognitive::autograd::requires_grad);
cognitive::tensor<float> b({{0.f, 1.f}});
cognitive::tensor<float> t({0.f});
auto value = loss::contrastive(a, b, t);
value.backward();
```

## See also

[Losses](index.md), [Optimizers](../optimizer/index.md)
