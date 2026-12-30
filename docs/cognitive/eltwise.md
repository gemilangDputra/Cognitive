# Element-wise Operations

## Arithmetic

`+ - * /` and unary `-` work between tensors (with broadcasting) or with a scalar. Named forms take a backend: `cognitive::add`, `subtract`, `multiply`, `divide`.

```cpp
auto c = a * 2.0f + b;
auto d = cognitive::add<cognitive::backend::native>(a, b);
```

- A scalar is converted to the element type only if its value survives (`tensor<int> + 2.7` is an error).
- On the CPU, integer overflow and division by zero are reported.
- `+= -= *= /=` work in place.

## Math functions

Each is available as `t.f()` and `cognitive::f(t)`, with an in-place `t.f_()`.

| Group | Functions |
| --- | --- |
| Basic | `abs`, `sign`, `square`, `sqrt`, `exp`, `log` (free function: `ln`) |
| Rounding | `floor`, `ceil`, `trunc`, `round` (half to even) |
| Extra | `cbrt`, `rsqrt`, `reciprocal`, `log2`, `log10`, `exp2` |
| Trigonometric | `sin`, `cos`, `tan`, `asin`, `acos`, `atan` |
| Hyperbolic | `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh` |

The free natural logarithm is `cognitive::ln`, because `cognitive::log` is the logging namespace. The in-place negation is `neg_()`.

## Power, clamping, pairwise

| Call | Result |
| --- | --- |
| `x.pow(e)`, `cognitive::pow(base, e)` | Power with tensor or scalar operands |
| `x.clamp(lo, hi)`, `clamp_min(lo)`, `clamp_max(hi)` | Limit values |
| `x.maximum(y)`, `x.minimum(y)` | Element-wise larger or smaller; NaN propagates |

## Comparisons and logic

`== != < > <= >=` and `! && ||` return `tensor<bool>` (no short-circuit). `& | ^` keep the element type. Comparisons are not differentiable.

## Notes

- In-place math is not recorded by autograd and is refused on tensors that require grad.
- `sign` and the rounding functions have zero gradient.

## See also

[Reductions](reduction.md), [Backends](backend.md)
