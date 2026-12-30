# Linear Algebra

Matrices are the last two dimensions; leading dimensions form a batch.

## Products

| Call | Result |
|---|---|
| `a.matmul(b)`, `cognitive::matmul<B>(a, b)` | Matrix product |
| `a.dot(b)`, `cognitive::dot<B>(a, b)` | NumPy-style `dot` for up to 2 dimensions |

## Solvers and decompositions

Each exists as `a.f(...)` and `cognitive::f<Backend>(a, ...)`.

| Function | Returns | Gradient |
|---|---|---|
| `solve(a, b)` | `x` with `a x = b` | Yes |
| `inv(a)` | Inverse | Yes |
| `det(a)` | Determinant | Yes |
| `trace(a)` | Sum of the main diagonal | Yes |
| `rank(a)`, `rank(a, tolerance)` | `tensor<std::int64_t>` | No |
| `cond(a)` | 2-norm condition number | No documented gradient |
| `cholesky(a)` | `l`, with `a = l lᵀ` | Yes |
| `qr(a)` | `qr_result{q, r}` | No |
| `lu(a)` | `lu_result{p, l, u}` | No |
| `svd(a)` | `svd_result{u, s, vh}` (reduced) | No |
| `eig(a)`, `eigvals(a)` | Complex values and vectors | No |
| `eigh(a)` | `eigh_result{values, vectors}`, symmetric input, ascending | No |
| `eigvalsh(a)` | Eigenvalues of a symmetric matrix | Yes |
| `schur(a)` | `schur_result{t, z}` | No |
| `lstsq(a, b)`, `lstsq(a, b, rcond)` | `lstsq_result{solution, residuals, rank, singular_values}` | `solution` only |

## Example

```cpp
cognitive::tensor<double> a({{4., 1.}, {1., 3.}});
cognitive::tensor<double> b({1., 2.});
auto x = a.solve(b);
auto [u, s, vh] = a.svd();
auto [q, r] = cognitive::qr(a);
```

## Constraints

- Element types are fractional; accelerators take `float` and `double`. `eig` and `eigvals` need `float`, `double` or `long double`.
- NaN or Inf input, or a non-finite result, is an error.
- A singular matrix is an error for `solve` and `inv`; its determinant is 0.
- Signs of singular vectors and QR factors can differ between backends.

## See also

[Backends](backend.md), [OpenCL](opencl.md)
