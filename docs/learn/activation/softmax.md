# Softmax

## Overview

Turns values into positive numbers that sum to 1 along one dimension.

## Definition

`softmax(x)_i = exp(x_i - m) / Σ_j exp(x_j - m)`, where `m` is the maximum along `dim`.

## Syntax

```cpp
// namespace cognitive::learn::activation
template<cognitive::backend::selector B = cognitive::backend::automatic, typename T>
cognitive::tensor<T> softmax(const cognitive::tensor<T>& a, std::ptrdiff_t dim = -1);
```

## Parameters

| Parameter | Type | Description |
|---|---|---|
| `a` | `tensor<T>` | Input; `T` is a fractional type |
| `dim` | `std::ptrdiff_t` | Dimension to normalize; default `-1` |

## Returns

A new tensor with the shape of `a`.

## Example

```cpp
#include <cognitive_learn/activation/activation.hpp>

namespace act = cognitive::learn::activation;

cognitive::tensor<float> x({-1.f, 0.f, 2.f});
auto y = act::softmax(x);
```

## Notes

- oneDNN handles large packed `float` tensors. `eigen`, `blas` and `lapack` are errors.
- An OpenCL overload exists; it ignores the backend argument.
- Layer form: `cognitive::learn::nn::softmax<T>` ([Layers](../nn/layer.md)).

## See also

[Index](index.md)
