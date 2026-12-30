# Softplus

## Overview

A smooth version of ReLU.

## Definition

`softplus(x) = log(1 + e^x)`. Gradient: `σ(x)`.

## Syntax

```cpp
// namespace cognitive::learn::activation
template<cognitive::backend::selector B = cognitive::backend::automatic, typename T>
cognitive::tensor<T> softplus(const cognitive::tensor<T>& a);

tensor<T>& softplus_(tensor<T>& x);   // in place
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
auto y = act::softplus(x);
```

## Notes

- Under `automatic`, oneDNN (`float`) or Eigen handle large packed tensors.
- An OpenCL overload exists; it ignores the backend argument.
- `softplus_` is not recorded by autograd.
- Layer form: `cognitive::learn::nn::softplus<T>` ([Layers](../nn/layer.md)).

## See also

[Index](index.md)
