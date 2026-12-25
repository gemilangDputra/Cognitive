# Cognitive Core

The tensor library in `include/cognitive/`. New here? Start with [Get Started](cognitive/get-started.md).

Design documents: [Autograd](cognitive/autograd.md) and [Memory](cognitive/memory.md).

- [Backends](#backends-native-first-accelerators-optional)
- [Layout](#layout-one-file-one-responsibility)
- [Save and Load](#save-and-load)
- [The Tensor](#the-tensor)
- [Linear Algebra](#linear-algebra)
- [Threading](#threading)

## Backends: Native First, Accelerators Optional

Everything works with the built-in native kernels. BLAS and oneDNN are optional accelerators: they are compiled in only when requested and are never required for basic functionality.

A backend is represented by a tag type, and backend-aware operations accept it as a template argument.

| Tag | Meaning |
| --- | --- |
| `backend::automatic` | Default. Selects the best compiled-in backend that can handle the operation, otherwise native |
| `backend::native` | Built-in kernels; supports any compatible element type and layout |
| `backend::blas` | CBLAS; supports `float` and `double`. [Convolution](cognitive_learn.md#convolution-functions) (learn module) runs as im2col + `gemm` |
| `backend::onednn` | oneDNN; supports `float`. Also used by [convolution](cognitive_learn.md#convolution-functions) in the learn module |
| `backend::eigen` | Eigen; supports `float` and `double` (see [Eigen Backend](#eigen-backend))|
| `backend::lapack` | LAPACK; `solve`, `inv`, `det` and `svd` for `float` and `double` (see [Linear Algebra](#linear-algebra)) |

### Backend Selection

```cpp
namespace be = cognitive::backend;

auto c = a.matmul(b);                       // automatic
auto c = cognitive::matmul<be::blas>(a, b); // strict BLAS
auto c = a.matmul<be::native>(b);           // native member form

auto s = cognitive::add<be::onednn>(x, y);
```

Backend-aware operations include `add`, `subtract`, `multiply`, `divide`, `maximum`, `minimum`, `abs`, `square`, `sqrt`, `exp`, `ln`, `clamp`, `dot`, and `matmul`.

An explicitly selected backend is **strict**:

- If it is not compiled in, the operation throws `std::logic_error`.
- If it cannot handle the element type or operand layout, the operation throws `std::invalid_argument`.
- It never silently falls back to another backend.

`backend::last_used()` reports which backend executed the last operation on the current thread. This is useful for tests and diagnostics.

Runtime switches only affect automatic selection:

```cpp
be::enable_blas(false);
be::enable_onednn(false);
```

### BLAS Backend

BLAS is used according to the operation shape and layout.

For matrix multiplication:

- `dot` is used for `1xK . Kx1`.
- `gemv` is used for matrix-vector and vector-matrix operations.
- `gemm` is used for general matrix multiplication.
- Transposes and row/column slices are passed without copying through leading dimensions.
- A batch multiplied by one shared matrix becomes one larger `gemm`.

Other accelerated operations:

- `+=` and `-=` on equal shapes use `axpy`.
- Scalar `*=` and `neg_()` use `scal`.
- `add` and `subtract` use `copy` and `axpy`.

### oneDNN Backend

oneDNN supports:

- `matmul`, including arbitrary strides and batches.
- Binary primitives: `add`, `sub`, `mul`, `div`, `max`, `min`.
- Broadcasting for binary operations.
- Element-wise primitives: `abs`, `square`, `sqrt`, `exp`, `log`, `clip`.

Primitives are cached per thread by shape.

Automatic dispatch selects oneDNN for sufficiently large products and large packed `float` tensors. Smaller operations may remain on native kernels because oneDNN dispatch overhead can outweigh the computational benefit. The threshold is controlled by `backend::onednn_min_elements`.

### Eigen Backend

Eigen runs, for `float` and `double`:

- **`matmul` and `dot`**: 2-d, batched and broadcast, vectors, strided and expanded operands.
- **Element-wise binary operations**: `add`, `subtract`, `multiply`, `divide`, `maximum`, `minimum` and `pow` (`maximum` and `minimum` propagate NaN like the generic loop).
- **Element-wise unary operations**: `abs`, `sign`, `square`, `sqrt`, `exp`, `ln`, `floor`, `ceil`, `round` (half to even), `clamp`, `clamp_min` and `clamp_max`.
- **Trigonometric and related functions**: `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`, `rsqrt`, `reciprocal`, `log2` and `log10`.
- **Linear algebra**: `solve`, `inv`, `det` and `svd` (see [Linear Algebra](#linear-algebra)).
- **In-place forms** of the above (`+=`, `*=`, `maximum_`, `sqrt_`, `clamp_`, `pow_`, and so on).

There is no Eigen kernel for `trunc`, `cbrt`, `exp2`, `neg` and the reductions; they run on the generic loop, and `trunc<backend::eigen>` reports an error.

Operands are broadcast and packed as needed; a single-value operand is passed as a number. Automatic dispatch uses Eigen after BLAS and oneDNN, only for large packed operands (`backend::eigen_min_elements` elements, `backend::eigen_min_matmul_work` multiply-adds for `matmul`) and never makes a hidden copy; broadcast operands stay on the generic loop.

Switch it off with `be::enable_eigen(false)`.

An explicit `<backend::eigen>` is strict: it reports an error if Eigen is not compiled in, the element type is not `float` or `double`, or Eigen has no kernel for the operation. Enable it with `-DCOGNITIVE_USE_EIGEN=ON`.

### Automatic Matmul Dispatch

The automatic selection order for `matmul` is:

1. BLAS
2. oneDNN (for sufficiently large products)
3. Native

### Backend Configuration

Example configuration with OpenBLAS and oneDNN:

```bash
cmake -S . -B build \
    -DCOGNITIVE_USE_BLAS=ON \
    -DBLA_VENDOR=OpenBLAS \
    -DCOGNITIVE_USE_ONEDNN=ON
```

Header and symbol overrides:

```bash
-DCMAKE_CXX_FLAGS='-DCOGNITIVE_CBLAS_HEADER=<mkl_cblas.h>'
-DCMAKE_CXX_FLAGS='-DCOGNITIVE_CBLAS_PREFIX=scipy_'
```

### Native Kernel

The native matrix multiplication kernel uses an `i-k-j` loop for better vectorization and splits rows across threads for sufficiently large products.

Non-arithmetic element types use a generic dot product implementation that does not require a zero value.

---

## Layout: One File, One Responsibility

Cognitive uses a modular internal header structure. Each file is designed to have a focused responsibility.

```text
include/cognitive/
  cognitive.hpp         umbrella (convenience; no library header needs it)
  ops/                  public operations, per group (#include <cognitive/ops/trig.hpp>)
  backend/              backend tags, selection and dispatch
  kernel/
    impl/               backend-independent implementation behind ops/: validation, autograd recording
    native/             built-in loops, any element type
    blas/ lapack/ eigen/ onednn/     accelerator kernels
  geometry/             shape, stride, layout, slice, broadcasting, views, iteration
  tensor/               the tensor: declaration, construction, access, random engine, scalar conversion
  autograd/  memory/  io/  log/  properties/
```

`ops/arithmetic.hpp` and a few other headers still hold their implementation.

### Architecture Principles

Views are implemented as pure functions:

```text
geometry -> geometry
```

They are independent of the element type. `tensor<T>` wraps these geometry operations and attaches autograd functionality.

### Include Graph

Every definition header includes `tensor/declaration.hpp` plus exactly the headers it needs, never `tensor/tensor.hpp`.

This prevents include cycles and allows individual headers to compile independently. It is enforced by the CTest test `header_self_contained`, which generates a translation unit for every header and verifies that it can be included independently and twice.

For normal usage, include:

```cpp
#include <cognitive/cognitive.hpp>
```

Alternatively:

```cpp
#include <cognitive/tensor/tensor.hpp>
```

Other headers are the internal building blocks of the library.

---

## Save and Load

`save` writes a tensor to a `.cten` file, and `load<T>` reads it back.

```cpp
#include <cognitive/cognitive.hpp>   // or <cognitive/io/save.hpp> and <cognitive/io/load.hpp>

cognitive::tensor<float> w = cognitive::tensor<float>::randn({3, 4});

cognitive::save(w, "weights");                              // writes weights.cten
auto a = cognitive::load<float>("weights");                 // reads weights.cten
auto b = cognitive::load<float>("weights.cten");            // the same file
auto c = cognitive::load<float>("weights", cognitive::layout::column_major);
auto g = cognitive::load<float>("weights", cognitive::autograd::requires_grad);

std::ostringstream out(std::ios::binary);                   // any binary stream works too
cognitive::save(w, out);
cognitive::io::cten_info info = cognitive::io::inspect("weights");   // type, shape and size, without the data
```

- **File name.** `.cten` is added unless the name already ends with it, in `save`, `load` and `inspect`. `"run.1"` is the file `run.1.cten`.
- **What is saved.** The shape and every element in logical (row-major) order. Views, slices and column-major tensors save by their content, and a file does not remember the memory layout. Gradients are not saved; ask for them on load with `autograd::requires_grad`.
- **Same type back.** The file records the name of its element type, and `load<T>` raises `std::invalid_argument` when it is not `T`'s. Nothing is converted.
- **Errors.** A missing file, a file that is not a cten file, a newer format version, or damaged or cut-short data raises `std::runtime_error` (codes 1101–1106). A wrong element type raises `std::invalid_argument` (1107).
- **Streams.** Records follow each other, so several tensors can be saved to one stream and loaded back in the same order.

### The `.cten` format

All integers are little-endian, so a file reads back on any machine.

```text
offset  size      field
0       4         magic number 43 54 45 4E ("CTEN")
4       2         format version (u16), 1
6       2         flags (u16), 0
8       4 + n     element type name: length n (u32), then n characters
..      4         rank (u32)
..      8 * rank  shape (u64 each)
..      8         size of the data in bytes (u64)
..      *         the elements, flat, row-major, each written by the codec of its type
```

### Which types can be saved: `io::codec<T>`

`save` and `load` accept only a tensor whose element type has an `io::codec`: a trait that says how the type encodes and decodes itself. `bool`, the integers (8 to 64 bits) and `float` / `double` have one. Any other type does not compile until it gets one:

```cpp
#include <cognitive/io/codec.hpp>

struct point { std::int32_t x, y; };

template<>
struct cognitive::io::codec<point> {
    static constexpr std::string_view name = "point.v1";        // stored in the file; keep it stable
    static constexpr std::size_t fixed_size = 8;                // optional: every value takes 8 bytes
    static void encode(const point& p, cognitive::io::writer& out) { out.put<std::uint32_t>(static_cast<std::uint32_t>(p.x)); out.put<std::uint32_t>(static_cast<std::uint32_t>(p.y)); }
    static point decode(cognitive::io::reader& in) { const auto x = in.get<std::uint32_t>(); const auto y = in.get<std::uint32_t>(); return {static_cast<std::int32_t>(x), static_cast<std::int32_t>(y)}; }
};
```

- `name` identifies the type in the file, so choose it once. Put a version in it if the encoding may change.
- `encode` and `decode` use `writer::put` and `reader::get` (little-endian), and `writer::string` and `reader::string` for text. Values may differ in size.
- With `fixed_size`, `load` checks the size of the data against the shape before reading, which catches damaged files early.
- Floating-point values keep their exact bits, NaN and -0 included. A `long double` that is not IEEE binary64 has no codec.

## The Tensor

A tensor is a handle consisting of:

- Geometry
- Shared storage
- Graph node

Copying a tensor, like creating a view, creates another handle referencing the same storage. No elements are copied. `copy()` performs a deep copy.

There is no separate view type.

### Construction and Factories

```cpp
auto a = tensor<double>::randn({3, 4});

auto z = tensor<float>::zeros({2, 3});

cognitive::random::seed(42);
```

Available factories: `empty`, `full`, `zeros`, `ones`, `eye`, `diag`, `from_flat`, `arange`, `linspace`, `rand`, `randn`, `randint`, and the `*_like` variants.

Every constructor and factory has a variant accepting `autograd::requires_grad`, creating a gradient-tracking leaf:

```cpp
tensor<double> x({3, 3}, autograd::requires_grad);

auto y = tensor<double>::randn(
    {3, 3},
    autograd::requires_grad
);
```

Integer tensors cannot require gradients and report the corresponding error.

### Element Types

Any default-constructible element type can be used. Operations are available according to the capabilities of the element type through Cognitive's duck-typing concepts.

For example:

- `tensor<std::string> + tensor<std::string>` works.
- Multiplication and `matmul` are unavailable for `std::string`.

Gradient tracking requires an element type behaving like a real number, represented by `properties::fractional_number<T>`. It must support conversion to and from `long double`, preserve fractional values, and provide the required arithmetic operations.

A compatible user-defined fixed-point type can therefore work with autograd just like `double`.

#### Numeric safety

- **Integers:** signed `+ - * /`, unary `-`, `abs` and `square` report overflow (`E0417`, `std::overflow_error`) and division by zero (`E0418`, `std::domain_error`, `bool` included, `INT_MIN / -1` is an overflow). Unsigned integers stay modular. A failing in-place operation leaves the target unchanged. `matmul`/`dot` on integers are not checked yet.
- **`sum` / `mean`:** accumulated in a wider type (128-bit integers, `double` with Neumaier compensation for floating types). A sum that does not fit the element type is `E0417`.
- **Scalars:** `tensor op scalar` (and `+=`, `maximum`, `pow`, bitwise) converts only when the value survives: `tensor<int> + 2.7`, `tensor<uint8_t> + (-1)` or `tensor<float> + 1e300` are `E0419`. `2.0` to int, NaN/Inf to float and ordinary rounding are accepted.
- **NaN:** `max`, `min`, `argmax`, `argmin` return the NaN (the first one for `arg*`) wherever it sits, like `maximum()` and `norm()`.
- **Autograd:** every storage has a `version()`. Backward functions that read a tensor's values (`a * b`, `a / b`, `exp`, ...) fail with `E0506` if it was modified in place after the forward pass.

### Eye and Diag

`eye` accepts a diagonal offset, and `diag` supports both directions of NumPy-style diagonal construction and extraction.

```cpp
auto i = tensor<int>::eye(3, 4, 1);

auto d = tensor<int>::diag({1, 2, 3});

auto e = tensor<int>::diag({1, 2}, -1);

auto v = tensor<double>::diag(m, 1);

m.diagonal(1).fill(7);
```

### Views (Never Copy)

```cpp
a.view();
a.as_const();

a.transpose(0, -1);
a.permute({2, 0, 1});

a.slice(1, 1, 3);
a.slice(1, slice{1, 100, 2});

a.select(0, -1);
a.unsqueeze(0);
a.squeeze();
a.squeeze(1);

a.expand({4, 3});

a.reshape({3, -1});
a.flatten();
a.flatten(1, 2);
```

Views share the underlying storage.

- `slice(dim, start, end)` uses strict `[start, end)` bounds. Out-of-range indices are errors.
- The `slice` range overload follows NumPy-style rules: bounds are clamped and negative indices are interpreted from the end.
- Slice steps must be greater than or equal
## Linear Algebra

All operations work on the last two dimensions; leading dimensions are a batch. Each is a free function and a member (`cognitive::qr(a)`, `a.qr()`).

| Call | Result | Gradient |
| --- | --- | --- |
| `solve(a, b)`, `inv(a)`, `det(a)` | tensor | yes |
| `svd(a)` | `{u, s, vh}` | no |
| `cholesky(a)` | `l`, with `a = l l^T` | yes |
| `qr(a)` | `{q, r}`, reduced | no |
| `lu(a)` | `{p, l, u}`, with `a = p l u` | no |
| `eigvals(a)`, `eig(a)` | complex `values`, `{values, vectors}` | no |
| `eigvalsh(a)` | ascending real values of a symmetric `a` | yes |
| `eigh(a)` | `{values, vectors}` of a symmetric `a` | no |
| `schur(a)` | `{t, z}`, with `a = z t z^T` (real Schur form) | no |
| `trace(a)` | sum of the main diagonal | yes |
| `rank(a)`, `rank(a, tolerance)` | `tensor<std::int64_t>` | no |
| `cond(a)` | 2-norm condition number | no |
| `lstsq(a, b)`, `lstsq(a, b, rcond)` | `{solution, residuals, rank, singular_values}` | `solution`, for full-rank `a` |

Backends: `native`, `eigen` and `lapack` (`cognitive::qr<cognitive::backend::lapack>(a)`; the default is automatic; members always use automatic). `trace` is native only; `rank`, `cond` and `lstsq` follow `svd`.

Value safety: NaN or Inf in an input is an error. `cholesky`, `eigh` and `eigvalsh` refuse a non-symmetric matrix. `cond` of a matrix whose smallest singular value is exactly 0 returns infinity. `eig` and `eigvals` need a floating-point element type, because the result is `std::complex<T>`.

## Threading

There is no thread-limit option anymore (`COGNITIVE_MAX_THREADS` and `config::max_threads()` were removed in 0.5.0).

Native kernels determine their thread usage based on available hardware resources, while external acceleration libraries manage their own thread pools.

Examples of environment variables used by external libraries:

```bash
OPENBLAS_NUM_THREADS=4
OMP_NUM_THREADS=4
```
