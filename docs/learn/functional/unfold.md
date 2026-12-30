# Unfold and Fold

## Syntax

```cpp
unfold(x, kernel, stride = 1, padding = 0, dilation = 1);
fold(columns, std::array<std::size_t, 2> output_size, kernel, stride = 1, padding = 0, dilation = 1);
unfold_nd<D>(x, options);   // D = 1, 2 or 3
fold_nd<D>(columns, output_size, options);
```

## Description

`unfold` turns sliding blocks into columns: `(N, C, H, W)` becomes `(N, C * K, L)`. `fold` is its adjoint and **adds** overlapping values, so `fold(unfold(x))` is not `x` when blocks overlap.

## Example

```cpp
namespace F = cognitive::learn::functional;
auto x = cognitive::tensor<float>::randn({1, 1, 4, 4});
auto c = F::unfold(x, 2, 2);                 // (1, 4, 4)
auto y = F::fold(c, {4, 4}, 2, 2);           // (1, 1, 4, 4)
```
