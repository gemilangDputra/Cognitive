# Negative Log-Likelihood

## Overview

Loss from log-probabilities and class indices.

## Definition

`e = -log_probs[target]`

## Syntax

```cpp
// namespace cognitive::learn::loss
template<typename T, typename I, device::kind D = device::kind::cpu>
tensor<T, D> nll(const tensor<T, D>& log_probs, const tensor<I, D>& target,
    reduction how = reduction::mean, std::ptrdiff_t dim = -1);
```

## Parameters

| Parameter | Type | Description |
|---|---|---|
| `log_probs` | `tensor<T, D>` | Logarithms of probabilities |
| `target` | `tensor<I, D>` | Whole-number class indices; shape of the input without `dim` |
| `how` | `reduction` | `mean` (default), `sum` or `none` |
| `dim` | `std::ptrdiff_t` | Class dimension; default `-1` |

## Returns

A 0-d tensor for `mean` and `sum`; one value per element or sample for `none`.

## Example

```cpp
#include <cognitive_learn/loss/nll.hpp>

namespace loss = cognitive::learn::loss;

cognitive::tensor<float> z({{-0.2f, -1.9f, -3.0f}}, cognitive::autograd::requires_grad);
cognitive::tensor<std::int64_t> t({0});
auto value = loss::nll(z, t);
value.backward();
```

## Notes

- `nll` expects log-probabilities, not probabilities.

## See also

[Losses](index.md), [Optimizers](../optimizer/index.md)
