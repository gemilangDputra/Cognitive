# Positional Encoding and RoPE

## Syntax

```cpp
template<typename T, device::kind D = device::kind::cpu>
tensor<T, D> positional_table(std::size_t length, std::size_t dim, std::size_t offset = 0);
tensor<T, D> positional_encoding(const tensor<T, D>& x, std::size_t offset = 0);
tensor<T, D> rotary_embedding(const tensor<T, D>& x, std::size_t offset = 0, double base = 10000.0);
```

## Description

Inputs have shape `(..., length, dim)`. `positional_encoding` adds a sinusoidal table (sine in even columns, cosine in odd ones). `rotary_embedding` rotates element pairs and needs an even `dim`. `offset` is the position of the first step.

## Example

```cpp
namespace F = cognitive::learn::functional;
auto x = cognitive::tensor<float>::randn({2, 5, 8});
auto y = F::positional_encoding(x);
auto z = F::rotary_embedding(x);
```
