# Pooling

## Syntax

```cpp
max_pool2d(x, kernel, stride = 0, padding = 0, dilation = 1, ceil_mode = false);
avg_pool2d(x, kernel, stride = 0, padding = 0, ceil_mode = false, count_include_pad = true);
global_avg_pool(x, bool keepdim = false);
```

`1d` and `3d` versions exist, and each also accepts an options struct.

## Description

A `stride` of 0 means the kernel size. `global_avg_pool` maps `(N, C, spatial...)` to `(N, C)`. The max gradient goes to the first largest element of a window. Backends: `native` and `onednn`.

## Example

```cpp
namespace F = cognitive::learn::functional;
auto x = cognitive::tensor<float>::randn({1, 3, 8, 8});
auto a = F::max_pool2d(x, 2);       // (1, 3, 4, 4)
auto b = F::global_avg_pool(x);     // (1, 3)
```
