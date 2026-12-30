# Backend Architecture

A backend is the code that runs a CPU operation. Selectors are types in `cognitive::backend`.

| Selector | Scope | Element types |
|---|---|---|
| `automatic` | Default: picks the best available, falls back to `native` | All |
| `native` | Built-in kernels, always available | All |
| `blas` | Products, convolution, some element-wise updates | `float`, `double` |
| `onednn` | Matmul, element-wise, convolution, pooling, RNN, softmax | `float` |
| `eigen` | Element-wise, matmul, linear algebra | `float`, `double` |
| `lapack` | Linear algebra | `float`, `double` |

Not every operation is available on every backend.

```cpp
namespace bk = cognitive::backend;
auto c = cognitive::matmul<bk::blas>(a, b);
auto x = cognitive::solve<bk::lapack>(a, rhs);
```

A named backend is **strict**: it reports an error if it is not compiled in or cannot run the call.

## Automatic thresholds

Accelerators are used for large operands: element-wise work from 16384 elements, linear algebra from 64 matrix entries.

## Runtime control (`automatic` only)

```cpp
bk::enable_blas(false);      // also enable_onednn, enable_eigen, enable_lapack
```

## Diagnostics

```cpp
namespace bk = cognitive::backend;
auto c = a.matmul(b);
std::cout << bk::to_string(bk::last_used()) << '\n';
```

`last_used()` is per thread. `bk::compiled_in<B>` and `bk::enabled<B>()` report availability.

Results can differ in the last digits between backends. OpenCL tensors accept and ignore the backend argument.
