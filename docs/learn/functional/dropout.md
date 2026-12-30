# Dropout

## Syntax

```cpp
template<typename T>
tensor<T> dropout(const tensor<T>& x, double p = 0.5, bool training = true);
```

## Parameters

| Parameter | Type | Description |
|---|---|---|
| `x` | `tensor<T>` | Input |
| `p` | `double` | Drop probability in `[0, 1]` |
| `training` | `bool` | When false, `x` is returned unchanged |

## Description

Zeros each element with probability `p` and scales the rest by `1 / (1 - p)`. The gradient uses the same mask. `cognitive::random::seed` makes CPU masks reproducible; an OpenCL overload draws a different mask on the device.

## Example

```cpp
auto x = cognitive::tensor<float>::ones({4});
auto y = cognitive::learn::functional::dropout(x, 0.3);
```
