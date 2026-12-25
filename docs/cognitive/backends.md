# Backends

A backend is the code that does the computation. The **native** kernels are always there. BLAS, LAPACK, Eigen and oneDNN are optional accelerators.

This page covers the core module.

## Enable them

Choose at configure time (see [BUILD.md](../BUILD.md)):

```bash
./build.sh --use-dependency blas,lapack,eigen,onednn
```

```bash
cmake -S . -B build -DCOGNITIVE_USE_BLAS=ON -DCOGNITIVE_USE_ONEDNN=ON
```

`lapack` implies `blas`. `<cognitive/config.hpp>` records what was built (`COGNITIVE_HAS_BLAS`, `config::has_blas`, and so on).

## Who runs what (`automatic`)

Without a template argument, the library picks for you. It tries the backends from left to right and ends on native.

| Operations | Order | Accelerator element types | When an accelerator is used |
| --- | --- | --- | --- |
| `matmul`, `dot` | BLAS, oneDNN, Eigen, native | BLAS and Eigen: `float`, `double`. oneDNN: `float`. | BLAS: any size it can address. oneDNN and Eigen: `M * N * K >= 65536`. |
| `+ - * /` | oneDNN, Eigen, native | oneDNN: `float`. Eigen: `float`, `double`. | Large operands (16384 elements or more) |
| `abs`, `square`, `sqrt`, `exp`, `ln` | oneDNN, Eigen, native | as above | Large operands |
| `sin`, `cos`, `tan`, `tanh`, `rsqrt`, `reciprocal`, `log2`, `log10`, `sign`, `pow` | Eigen, native | `float`, `double` | Large operands |
| `clamp`, `maximum`, `minimum` | oneDNN, Eigen, native | as above | Large operands |
| `solve`, `inv`, `det`, `svd`, `cholesky`, `qr`, `lu`, eigenvalues | LAPACK, Eigen, native | `float`, `double` | Matrices with 64 entries or more |
| `+=`, `-=` with an equal shape, `*=` by a scalar | BLAS (`axpy`, `scal`) | `float`, `double` | The target is contiguous and row-major |
| `cbrt`, `exp2`, `sum`, `mean` | native | all | — |

Element-wise accelerators also depend on the memory layout: a sliced or transposed operand may run on the native loop.

## Name a backend

```cpp
namespace bk = cognitive::backend;

auto c = cognitive::matmul<bk::blas>(a, b);
auto x = cognitive::solve<bk::lapack>(a, rhs);
auto y = cognitive::matmul<bk::native>(a, b);
```

A named backend is **strict**. It never falls back silently:

- `E0702` if it is not compiled in.
- `E0703` if it cannot run the call (element type, operation or layout).

| Backend | What you can ask of it |
| --- | --- |
| `native` | Everything |
| `blas` | `matmul`, `dot`, and `+` / `-` of equal shapes (no broadcasting). No linear algebra. |
| `onednn` | `matmul` and many element-wise operations, `float` only. No linear algebra. |
| `eigen` | `matmul`, element-wise math, linear algebra; `float` and `double` |
| `lapack` | Linear algebra only; `float` and `double` |

## Switch off at run time

```cpp
bk::enable_blas(false);      // also enable_onednn, enable_eigen, enable_lapack
```

The switches are global and affect `automatic` only.

## See which one ran

```cpp
auto c = a.matmul(b);
std::cout << bk::to_string(bk::last_used()) << '\n';   // e.g. "blas"
```

`last_used()` is per thread. It is meant for tests and diagnostics, and operations that do not dispatch (such as `sum`) do not change it.

Some fallbacks are reported as info (`I0701`, `I0704`). Show them with `cognitive::log::set_level(spdlog::level::info)`.

## Results and errors

- Backends add in different orders, so floating point results can differ in the last digits. Compare with a tolerance. Use `native` when you need the same code path on every build.
- The linear algebra rules are the same on every backend: NaN or Inf in the input is an error (`E0414`), and so is a non-finite result from a finite input (`E0415`).

## Threads

BLAS and oneDNN use their own thread pools. Limit them as usual, for example with `OPENBLAS_NUM_THREADS` or `OMP_NUM_THREADS`. See [Threading](threading.md).
