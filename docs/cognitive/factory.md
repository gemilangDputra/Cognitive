# Factories and Initialization

Static members of `tensor<T>`. `shape` is a `cognitive::shape_t`.

## Constant values

| Factory | Result |
| --- | --- |
| `empty(shape, layout)` | Uninitialized elements |
| `zeros(shape, layout)`, `ones(shape, layout)` | Filled with 0 or 1 |
| `full(shape, value, layout)` | Filled with `value` |
| `empty_like(t)`, `zeros_like(t)`, `ones_like(t)`, `full_like(t, value)` | Shape and layout of `t` |
| `from_flat(shape, span, layout)` | From values in row-major order |

## Ranges

| Factory | Result |
| --- | --- |
| `arange(stop)` | `0, 1, ..., stop-1` |
| `arange(start, stop, step = 1)` | Stops before `stop` |
| `linspace(start, stop, num, endpoint = true)` | `num` evenly spaced values |

## Matrices

| Factory | Result |
| --- | --- |
| `eye(n)`, `eye(n, m)` | Ones on the main diagonal |
| `eye(n, m, k, layout)` | Ones on diagonal `k` |
| `diag({values}, k = 0)` | Square matrix with `values` on diagonal `k` |
| `diag(v, k = 0)` | 1-D gives a matrix, 2-D gives its diagonal as a vector |

Free forms `cognitive::eye<T>(...)` and `cognitive::diag(v, k)` are also available.

## Random

| Factory | Distribution | Element types |
| --- | --- | --- |
| `rand(shape)`, `rand(shape, low, high)` | Uniform, `[0, 1)` or `[low, high)` | Fractional |
| `randn(shape)`, `randn(shape, mean, stddev)` | Normal | Fractional |
| `randint(low, high, shape)` | Uniform integers `[low, high)` | Integers |

`cognitive::random::seed(value)` makes these reproducible. One engine is shared by the library.

## Gradient-tracking leaves

Pass `cognitive::autograd::requires_grad` as the argument after the factory's values. For `linspace` with `endpoint`, it comes last.

## Example

```cpp
using T = cognitive::tensor<float>;
cognitive::random::seed(42);

auto a = T::zeros({2, 3});
auto b = T::arange(0.f, 1.f, 0.25f);
auto c = T::linspace(0.f, 1.f, 5);
auto d = T::randn({3, 3}, cognitive::autograd::requires_grad);
std::vector<float> values{1, 2, 3, 4};
auto e = T::from_flat({2, 2}, values);
```
