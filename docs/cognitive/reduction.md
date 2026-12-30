# Reductions

Each is a member and a free function. Without `dim`, the result is 0-d. With `dim`, `keepdim` keeps the reduced dimension with size 1.

| Member | Result | Gradient |
| --- | --- | --- |
| `sum(dim, keepdim)` | Sum, same element type | Yes |
| `mean(dim, keepdim)` | `sum / count` in `T` | Yes |
| `max(...)`, `min(...)` | Extreme value | Yes |
| `argmax(...)`, `argmin(...)` | `tensor<std::int64_t>` | No |
| `norm(p = 2.0)`, `norm(p, dim, keepdim)` | p-norm | Yes |
| `length(...)` | Euclidean norm | Yes |
| `distance(other, p = 2.0)` | `norm(a - b, p)` | Yes |
| `all()`, `any()` | `tensor<bool>` with `dim` | No |

`cognitive::all(t)` and `cognitive::any(t)` without `dim` return a plain `bool`; the members return `bool` too.

## Behavior

- `mean` of an integer tensor uses integer division.
- An integer sum that does not fit the element type is an error.
- `max`, `min`, `argmax`, `argmin` reject empty input. The first of equal elements wins.
- In `argmax` and `argmin`, the first NaN wins.
- `argmax()` without `dim` indexes the flattened row-major order.
- `norm` accepts `p` of 0, 1, 2, any other value, and ±infinity. The gradient at a zero norm is 0.

## Example

```cpp
cognitive::tensor<float> x({{1.f, 5.f}, {7.f, 3.f}});
auto total = x.sum();             // 16
auto col   = x.mean(0);           // [4, 4]
auto idx   = x.argmax(1);         // [1, 0]
auto n     = x.norm(2.0, 1, true);
```
