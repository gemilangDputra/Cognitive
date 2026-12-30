# Data

Header: `<cognitive_learn/data/data.hpp>`. Namespace: `cognitive::learn::data`.

## Types

```cpp
enum class batch_layout { columns, batch_first };

template<class T> struct sample { tensor<T> input; tensor<T> target; };
template<class T, device::kind D = device::kind::cpu> struct mini_batch { tensor<T, D> input; tensor<T, D> target; };
```

| Layout | One sample input / target | Batch |
|---|---|---|
| `columns` (default) | `(features, 1)` / `(classes, 1)` | `(features, N)` |
| `batch_first` | `(features...)` / `(classes)` | `(N, features...)` |

`nn::batch_layout`, `nn::sample` and `nn::mini_batch` are aliases.

## Functions

```cpp
mini_batch<T> make_batch(samples, batch_layout layout = batch_layout::columns);
mini_batch<T> make_batch(samples, order, begin, end, layout);
mini_batch<T, D> to_device<D>(batch);
```

All samples must have the same shapes.

## Example

```cpp
namespace data = cognitive::learn::data;
std::vector<data::sample<float>> samples{
    {cognitive::tensor<float>({1.f, 2.f}), cognitive::tensor<float>({1.f, 0.f})}};
auto batch = data::make_batch(samples, data::batch_layout::batch_first);   // input (1, 2)
```

## Scope

There are no built-in dataset readers or data loader classes; build `sample` objects in your own code.
