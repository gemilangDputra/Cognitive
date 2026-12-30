# Transposed and Pointwise Convolution

## Syntax

```cpp
transposed_conv2d(x, w, stride = 1, padding = 0, output_padding = 0, dilation = 1, groups = 1);
transposed_conv2d(x, w, bias, stride = 1, padding = 0, output_padding = 0, dilation = 1, groups = 1);
pointwise_conv2d(x, w);
pointwise_conv2d(x, w, bias);
```

1-D and 3-D versions exist. An options struct (`stride`, `padding`, `output_padding`, `dilation`, `groups`) can replace the numbers.

## Shapes

- Input `(N, C_in, ...)` or `(C_in, ...)`
- Transposed weight `(C_in, C_out / groups, kernel...)`; bias `(C_out)`
- Output size: `(in - 1) * stride - 2 * padding + dilation * (kernel - 1) + output_padding + 1`
- Pointwise (1×1) weight: `(C_out, C_in)`

`output_padding` must be smaller than the stride.

## Example

```cpp
namespace F = cognitive::learn::functional;
auto x = cognitive::tensor<float>::randn({1, 4, 4, 4});
auto w = cognitive::tensor<float>::randn({4, 2, 3, 3});
auto y = F::transposed_conv2d(x, w, 2, 1, 1);   // (1, 2, 8, 8)
```
