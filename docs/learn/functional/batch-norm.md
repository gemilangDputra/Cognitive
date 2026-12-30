# Batch Normalization

## Syntax

```cpp
template<typename T, device::kind D>
tensor<T, D> batch_norm(const tensor<T, D>& x, tensor<T, D>& running_mean, tensor<T, D>& running_var,
    const tensor<T, D>& weight, const tensor<T, D>& bias, bool training,
    double momentum = 0.1, double eps = 1e-5, std::ptrdiff_t channel_dim = 1);
// a second overload omits weight and bias
```

## Parameters

| Parameter | Type | Description |
|---|---|---|
| `x` | `tensor` | At least 2 dimensions |
| `running_mean`, `running_var` | `tensor&` | Statistics of shape `(C)` |
| `weight`, `bias` | `tensor` | Per-channel scale and shift `(C)` |
| `training` | `bool` | Use batch statistics and update the running ones |
| `momentum` | `double` | `running = (1-m) running + m batch` |
| `channel_dim` | `std::ptrdiff_t` | 1 for `(N, C, ...)`, 0 for `(C, N)` |

## Notes

Training needs more than one value per channel. The running variance uses the unbiased batch variance. Running statistics get no gradient.

## Example

```cpp
namespace F = cognitive::learn::functional;
auto x = cognitive::tensor<float>::randn({8, 4});
auto mean = cognitive::tensor<float>::zeros({4});
auto var = cognitive::tensor<float>::ones({4});
auto y = F::batch_norm(x, mean, var, true);
```
