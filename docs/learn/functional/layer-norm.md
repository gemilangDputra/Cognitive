# Layer Normalization

## Syntax

```cpp
tensor<T, D> layer_norm(const tensor<T, D>& x, const shape_t& normalized_shape, double eps = 1e-5);
tensor<T, D> layer_norm(const tensor<T, D>& x, const shape_t& normalized_shape,
                        const tensor<T, D>& weight, const tensor<T, D>& bias, double eps = 1e-5);
```

## Description

Computes `(x - mean) / sqrt(var + eps)` over the last dimensions given by `normalized_shape`, using the biased variance. `weight` and `bias` must have exactly that shape.

## Example

```cpp
auto x = cognitive::tensor<float>::randn({2, 16});
auto y = cognitive::learn::functional::layer_norm(x, {16});
```
