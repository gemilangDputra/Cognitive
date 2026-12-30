# Convolution

## Overview

`conv1d`, `conv2d` and `conv3d` compute cross-correlation with stride, padding, dilation and groups.

## Syntax

```cpp
// conv1d and conv3d have the same forms
tensor<T> conv2d(x, weight, std::size_t stride = 1, std::size_t padding = 0,
                 std::size_t dilation = 1, std::size_t groups = 1);
tensor<T> conv2d(x, weight, bias, std::size_t stride = 1, std::size_t padding = 0,
                 std::size_t dilation = 1, std::size_t groups = 1);
tensor<T> conv2d(x, weight, const conv2d_options& options);
tensor<T> conv2d(x, weight, bias, const conv2d_options& options);
```

The backend is an optional template argument: `F::conv2d<cognitive::backend::native>(...)`.

## Parameters

| Parameter | Shape (2-D) | Description |
|---|---|---|
| `x` | `(N, C, H, W)` or `(C, H, W)` | Input |
| `weight` | `(O, C / groups, KH, KW)` | Kernels |
| `bias` | `(O)` | Optional |
| `options` | | `stride`, `padding`, `dilation` (arrays), `groups` |

## Notes

`automatic` uses oneDNN, BLAS or native kernels. Eigen and LAPACK have no convolution. Autograd covers input, weight and bias; the backward pass is not differentiable.

## Example

```cpp
namespace F = cognitive::learn::functional;
auto x = cognitive::tensor<float>::randn({1, 3, 8, 8});
auto w = cognitive::tensor<float>::randn({4, 3, 3, 3});
auto y = F::conv2d(x, w, 1, 1);   // (1, 4, 8, 8)
```
