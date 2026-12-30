# Flatten

## Syntax

```cpp
template<typename T, device::kind D = device::kind::cpu>
tensor<T, D> flatten(const tensor<T, D>& x, std::ptrdiff_t start_dim = 0, std::ptrdiff_t end_dim = -1);
```

## Description

Merges dimensions `start_dim` through `end_dim`. Returns a view when possible. Negative dimensions count from the end.

The default `start_dim` is **0** here, but **1** in `nn::flatten`.

## Example

```cpp
namespace F = cognitive::learn::functional;
auto x = cognitive::tensor<float>::zeros({2, 3, 4, 4});
auto y = F::flatten(x, 1);   // (2, 48)
```
