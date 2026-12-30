# GELU

## Overview

Gaussian error linear unit, exact (erf) form.

## Definition

`gelu(x) = 0.5 x (1 + erf(x / √2))`.

## Syntax

```cpp
// namespace cognitive::learn::activation
template<cognitive::backend::selector B = cognitive::backend::automatic, typename T>
cognitive::tensor<T> gelu(const cognitive::tensor<T>& a);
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
auto y = act::gelu(x);
```

## Notes

- oneDNN handles large packed `float` tensors. There is no Eigen kernel, so `backend::eigen` is an error.
- An OpenCL overload exists; it ignores the backend argument.
- Layer form: `cognitive::learn::nn::gelu<T>` ([Layers](../nn/layer.md)).

## See also

[Index](index.md)
