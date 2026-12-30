# ReLU

## Overview

Rectified linear unit.

## Definition

`relu(x) = max(x, 0)`. Gradient: 1 where `x > 0`, else 0.

## Syntax

```cpp
// namespace cognitive::learn::activation
template<cognitive::backend::selector B = cognitive::backend::automatic, typename T>
cognitive::tensor<T> relu(const cognitive::tensor<T>& a);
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
auto y = act::relu(x);
```

## Notes

- Under `automatic`, oneDNN or Eigen handle large packed tensors. NaN propagates.
- An OpenCL overload exists; it ignores the backend argument.
- Layer form: `cognitive::learn::nn::relu<T>` ([Layers](../nn/layer.md)).

## See also

[Index](index.md)
