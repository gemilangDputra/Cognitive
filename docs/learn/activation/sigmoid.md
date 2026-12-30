# Sigmoid

## Overview

Logistic sigmoid.

## Definition

`σ(x) = 1 / (1 + e^(-x))`. Gradient: `y(1 - y)`.

## Syntax

```cpp
// namespace cognitive::learn::activation
template<cognitive::backend::selector B = cognitive::backend::automatic, typename T>
cognitive::tensor<T> sigmoid(const cognitive::tensor<T>& a);

tensor<T>& sigmoid_(tensor<T>& x);   // in place
```

## Parameters

| Parameter | Type | Description |
|---|---|---|
| `a` | `tensor<T>` | Input; `T` is a fractional type |

## Returns

A new tensor with the shape of `a`.

## Example

```cpp
#include <cognitive_learn/activation/activation.hpp>

namespace act = cognitive::learn::activation;

cognitive::tensor<float> x({-1.f, 0.f, 2.f});
auto y = act::sigmoid(x);
```

## Notes

- Under `automatic`, oneDNN or Eigen handle large packed tensors.
- An OpenCL overload exists; it ignores the backend argument.
- `sigmoid_` is not recorded by autograd.
- Layer form: `cognitive::learn::nn::sigmoid<T>` ([Layers](../nn/layer.md)).

## See also

[Index](index.md)
