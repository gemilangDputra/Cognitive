# Cognitive

A header-only **C++20** tensor library (v0.5.0): numpy-style construction and views,
broadcasting, `+ - * /` (also `+= -= *= /=`), comparisons and boolean logic,
`sum` / `mean` / `max` / `min` / `dot` / `all` / `any`, element-wise `abs` / `maximum` / `minimum` / `clamp` / `sqrt` / ...,
`eye` / `diag`, `matmul` (native kernel plus optional BLAS and oneDNN backends, selectable per call),
reverse-mode autograd with `no_grad`, a pretty printer, and a
catalogued error/warning system built on spdlog. Any element type works
(duck typing).

```cpp
#include <iostream>
#include <cognitive/cognitive.hpp>

int main() {
    using cognitive::tensor;
    namespace autograd = cognitive::autograd;

    tensor<double> x({{1, 2}, {3, 4}});
    tensor<double> w({{0.5, -1}, {2, 0.25}}, autograd::requires_grad);

    auto loss = (x.matmul(w) * 2.0).sum();       // recorded in the graph
    loss.backward();                             // d loss / d w
    std::cout << *w.grad() << '\n';

    {
        autograd::no_grad_guard guard;           // inference: nothing is recorded
        auto y = x.matmul(w);
    }
}
```

## Build

```sh
cmake -S . -B build && cmake --build build && ctest --test-dir build
```

Requires CMake >= 3.18, a C++20 compiler (tested with GCC 13) and
[spdlog](https://github.com/gabime/spdlog) (>= 1.9): found with
`find_package(spdlog)`, otherwise downloaded at configure time (header-only
flavour, nothing extra to link).

| Option | Default | Meaning |
| --- | --- | --- |
| `COGNITIVE_USE_BLAS` | `OFF` | Enable the BLAS backend: `gemm`, `gemv`, `dot`, `axpy`, `scal` (see below). |
| `COGNITIVE_USE_LAPACK` | `OFF` | Link LAPACK (implies BLAS). Not used by any operation yet. |
| `COGNITIVE_USE_ONEDNN` | `OFF` | Enable the oneDNN backend: `matmul`, binary and eltwise primitives (`float`). |
| `COGNITIVE_USE_EIGEN` | `OFF` | Link Eigen. Not used by any operation yet. |
| `COGNITIVE_FETCH_SPDLOG` | `ON` | Download spdlog when `find_package` cannot find it. |
| `COGNITIVE_SANITIZER` | | `address`, `undefined` or `thread`. |

There is no thread-limit option any more (`COGNITIVE_MAX_THREADS` and `config::max_threads()` were removed in
0.5.0): the native kernels size themselves from the hardware, and BLAS / oneDNN use their own pools
(`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, ...).

## Backends: native first, accelerators optional, selectable per call

Everything works with the built-in kernels. BLAS and oneDNN are *accelerators*: compiled in only when asked
for, never required. A backend is a tag type, and every backend-aware operation takes it as a template argument:

| Tag | Meaning |
| --- | --- |
| `backend::automatic` | **the default**: best compiled-in backend that can take the call, else native; never fails because of a backend |
| `backend::native` | the built-in kernels: any element type, any layout |
| `backend::blas` | CBLAS (`float`, `double`) |
| `backend::onednn` | oneDNN (`float`) |

```cpp
namespace be = cognitive::backend;
auto c = a.matmul(b);                          // automatic
auto c = cognitive::matmul<be::blas>(a, b);    // strict: BLAS or an error
auto c = a.matmul<be::native>(b);              // member form
auto s = cognitive::add<be::onednn>(x, y);     // also subtract, multiply, divide, maximum, minimum, abs, square, sqrt, exp, ln, clamp, dot
```

An explicit backend is strict: when it is not compiled in (`std::logic_error`), or cannot take the element
type or operand layout (`std::invalid_argument`), the call reports an error instead of running somewhere else.
`be::last_used()` tells which backend ran the last operation on this thread (tests, diagnostics), and the run-time
switches only steer `automatic`:

```cpp
be::enable_blas(false);      // automatic no longer picks BLAS
be::enable_onednn(false);    // ... nor oneDNN
```

**BLAS** is used as well as the library can: the shape picks the routine (`dot` for `1xK . Kx1`, `gemv` for
matrix . vector and vector . matrix, `gemm` otherwise); transposes and row/column slices go in without a copy
(leading dimensions); a batch times one shared matrix becomes **one** big `gemm`; `+=` / `-=` of equal shapes
use `axpy`, `*=` by a scalar and `neg_()` use `scal`, and `add` / `subtract` use `copy` + `axpy`.

**oneDNN** runs `matmul` (arbitrary strides, batches), the binary primitives (`add sub mul div max min`, with
broadcasting) and the eltwise primitives (`abs square sqrt exp log clip`). Primitives are cached per thread by
shape. On `automatic` it takes large products and large packed `float` tensors only (`backend::onednn_min_elements`);
below that the call overhead is not worth it.

`automatic` order for `matmul`: BLAS, then oneDNN (large products), then native. Header / symbol overrides:

```sh
cmake -B build -DCOGNITIVE_USE_BLAS=ON -DBLA_VENDOR=OpenBLAS -DCOGNITIVE_USE_ONEDNN=ON
#   -DCMAKE_CXX_FLAGS='-DCOGNITIVE_CBLAS_HEADER=<mkl_cblas.h>'
#   -DCMAKE_CXX_FLAGS='-DCOGNITIVE_CBLAS_PREFIX=scipy_'
```

The native kernel uses an `i-k-j` loop (vectorisable) and splits rows across threads for large products;
non-arithmetic element types use a generic dot product that needs no zero.

## Layout: one file, one responsibility

```
include/cognitive/
  cognitive.hpp         umbrella
  config.hpp            compile-time configuration
  core/                 shape_t, geometry, layout, slice, shape_text
  log/                  severity, codes (the archive), logger (spdlog), report (raise/warn/info)
  shape/                pure geometry functions: validate, broadcast, views, reshape
  memory/               allocator, aligned_deleter, storage (reader/writer locked)
  autograd/             mode (no_grad), node, record, engine (backward), requires_grad tag
  tensor/               declaration.hpp (the class, no definitions), tensor.hpp (public:
                        declaration + every definition) and one file per responsibility:
                        constructors, factories, range_factories, random_factories,
                        access, views, reshape, copy, autograd_api, element_ref, indexing
  ops/                  elementwise (kernels), elementwise_dispatch (backend in front of them),
                        functors, accumulate, reduce_dim (kernel), arithmetic, inplace,
                        compare, logical (! && || & | ^, all, any), reduce (sum, mean),
                        extrema (max, min), pairwise (maximum, minimum), clamp, unary_math
                        (abs, sign, square, sqrt, exp, log, floor, ceil, trunc, round),
                        inplace_math (the same, writing into the tensor), dot, matmul_plan,
                        matmul_native, matmul (dispatch + autograd), functional (free functions),
                        paired_read
  backend/              tags (automatic / native / blas / onednn), selection (run-time switches,
                        last_used), dispatch (matmul), blas (gemm gemv dot axpy scal copy),
                        onednn (matmul, binary, eltwise), algorithms
  detail/               iterate (n-ary strided walk), nested_list, random, parallel
  properties/           is_contiguous, duck-typing concepts, one topic per file: is_can_binary (can_add/sub/mul/div),
                        is_can_unary (can_neg), is_can_compare (can_equal/less/..., truthy), is_can_cast (can_cast,
                        can_print, keeps_fraction), is_number_like (number_like, fractional_number, whole_number,
                        can_mean), is_can_math (can_order, can_abs, can_sign, can_square, can_float_math);
                        is_can_arithmetic includes them all, so the old include keeps working
  io/                   print_option, formatting, operator<<
```

Views are pure functions `geometry -> geometry` (`shape/`), independent of the
element type; `tensor<T>` only wraps them and attaches autograd.

**Include graph.** Every definition header includes `tensor/declaration.hpp` plus
exactly what it uses, never `tensor/tensor.hpp`, so there is no include cycle and
each header compiles alone and twice in a row. This is enforced: the CTest test
`header_self_contained` builds one generated translation unit per header. Use
`<cognitive/cognitive.hpp>` (or `tensor/tensor.hpp`) in your code; the other headers
are the parts it is made of.

## The tensor

A tensor is a *handle* (geometry + shared storage + graph node). Copying it, like
every view function, makes another handle on the **same** storage and copies no
elements; `copy()` is the deep copy. There is no separate view type.

```cpp
auto a = tensor<double>::randn({3, 4});         // also rand, randint, arange, linspace,
auto z = tensor<float>::zeros({2, 3});          //   zeros/ones/full/empty/eye, *_like, from_flat
cognitive::random::seed(42);                    // reproducible random factories
```

Every constructor and factory (nested braces, `empty`, `full`, `zeros`, `ones`,
`*_like`, `eye`, `diag`, `from_flat`, `arange`, `linspace`, `rand`, `randn`, `randint`) has a
variant taking `autograd::requires_grad` that makes the result a gradient-tracking leaf:
`tensor<double>::randn({3, 3}, autograd::requires_grad)`. (`tensor<int>` reports the usual
"only floating point tensors can require gradients" error.)

Any default-constructible element type works; operations exist exactly when the
type supports them (`properties::can_add<T>` ...), gradients need a type that
behaves like a real number (`properties::fractional_number<T>`: converts to and
from `long double`, keeps fractions, `+ - * /`, unary `-`), so a user-defined
fixed-point type works just like `double`. `tensor<std::string> + tensor<std::string>` works, `*` and
`matmul` do not compile for it.

`eye` takes a diagonal offset and `diag` works both ways (numpy `diag`):

```cpp
auto i = tensor<int>::eye(3, 4, 1);              // ones on the diagonal above the main one
auto d = tensor<int>::diag({1, 2, 3});           // 3x3 with 1 2 3 on the diagonal
auto e = tensor<int>::diag({1, 2}, -1);          // 3x3, below the main diagonal
auto v = tensor<double>::diag(m, 1);             // 2-d input: that diagonal as a vector
m.diagonal(1).fill(7);                           // diagonal() is a writable view
```

### Views (never copy)

```cpp
a.view();   a.as_const();
a.transpose(0, -1);   a.permute({2, 0, 1});
a.slice(1, 1, 3);                 // strict [1, 3): out of range is an error
a.slice(1, slice{1, 100, 2});     // numpy rules: clamped, negative from the end
a.select(0, -1);   a.unsqueeze(0);   a.squeeze();   a.squeeze(1);
a.expand({4, 3});                 // broadcast_to: stride 0, no memory
a.reshape({3, -1});   a.flatten();   a.flatten(1, 2);
```

`reshape`/`flatten` return views only. When the strides do not allow it (a
transpose that cannot be flattened, say) they fail and name the way out:
`t.copy().reshape(...)`. `slice` steps must be >= 1 (strides are unsigned).

Indexing is `operator()` (the `[]` operator was removed); indices may be negative:

```cpp
a(0, -1) = 5;                     // element_ref: takes the lock per access
double v = a(1, 2);               // value
auto col = a(slice{}, 1);         // slices keep a dimension, integers drop it
```

**In-place views.** Every view function has a trailing-underscore form that turns the handle itself into the
view (`t.transpose_(0, 1)` is `t = t.transpose(0, 1)`): `transpose_ permute_ slice_ select_ unsqueeze_ squeeze_
expand_ reshape_ flatten_ diagonal_`. No element moves, other handles are unaffected, and if the call fails the
handle is unchanged.

**Const views.** A view function called on a `const` tensor returns a *const
view* (`is_read_only()`): readable, never writable, and it stays const through
copies and further views.

### Arithmetic

`+ - * /`, unary `-`, with numpy broadcasting. The right or left operand may be a
scalar (`a * 2`, `1 - a`, `x / 2.5`): it is converted to the element type, then
broadcast like a 0-d tensor. In-place forms `+= -= *= /=` take a tensor (broadcast to
the target, which they may not enlarge) or a scalar and write through every handle on the
storage; on a tensor that requires grad they log a warning, like `fill`. They use BLAS `axpy` / `scal` or
oneDNN when the target is one packed run (see Backends).

### Element-wise math

`abs sign square sqrt exp log floor ceil trunc round` (round half to even), `maximum(a, b)` / `minimum(a, b)` (two
tensors that broadcast, or a tensor and a scalar: `maximum(x, 0.f)` is relu; NaN propagates), and
`clamp(x, lo, hi)` / `clamp_min` / `clamp_max` (scalar or tensor bounds; `lo > hi` gives `hi`, like `np.clip`).
They need only what they use: `abs` needs `-x` and `<`, `maximum` / `clamp` only `<` (so `tensor<std::string>`
works), the rest a fractional number. All are differentiable (gradients of `maximum` split in half on ties;
`sign`, `floor`, ... have zero gradient) and all take a backend: `abs<backend::onednn>(t)`.

```cpp
auto y = x.abs();                 auto y = cognitive::abs(x);
auto r = cognitive::maximum(x, 0.f);                  // relu
auto c = x.clamp(-1.f, 1.f);      x.clamp_(-1.f, 1.f);        // in place: trailing underscore
x.neg_().abs_().sqrt_();          // neg_ abs_ sign_ square_ sqrt_ exp_ log_ floor_ ceil_ trunc_ round_
                                  // clamp_ clamp_min_ clamp_max_ maximum_ minimum_
```

The natural logarithm is `x.log()` and the free function `cognitive::ln(x)`: `cognitive::log` is the
namespace of the report system, so a function cannot have that name.

### Free functions

Every operation also exists as a free function in `cognitive::`, so `t.max(1)` and `cognitive::max(t, 1)` are
the same call: `sum mean max min all any dot matmul add subtract multiply divide maximum minimum clamp abs ...`,
the views (`transpose permute select unsqueeze squeeze expand reshape flatten diagonal`; a view of a non-const
tensor stays writable), `copy`, `detach`, `eye<T>(n)` and `diag(v, k)`. (`slice` stays a member because
`cognitive::slice` is the range type.) `max` / `min` are the reductions; use `maximum` / `minimum` for the
element-wise pair.

### Comparisons and boolean logic

`== != < > <= >=` are element-wise and give a `tensor<bool>`; the other operand is a
tensor (broadcast) or a scalar, which is compared as it is (`tensor<int> < 2.5` does not
truncate 2.5). `!`, `&&`, `||` use the truth value of each element (both sides are always
evaluated), and `& | ^` keep the element type (`tensor<bool>`, integers). A tensor has no
`operator bool`, reduce it instead:

```cpp
auto mask = (x > 0) && (x < 10);
if ((x == y).all()) { ... }          // bool; empty tensor: true
bool any_big = (x > 100).any();      // bool; empty tensor: false
auto per_row = (x > 0).all(1);       // tensor<bool>, also all(dim, keepdim) / any(dim, keepdim)
```

### Reductions

`sum()`, `mean()`, `max()`, `min()` (0-d result) and the `dim` forms `sum(dim, keepdim)`,
`mean(dim, keepdim)`, `max(dim, keepdim)`, `min(dim, keepdim)`; `max`/`min` only need
`T < T` and report an empty input as an error; `mean` of an integer tensor divides as
integers do. `a.dot(b)` / `cognitive::dot(a, b)` is numpy `dot` up to 2 dimensions (1-d . 1-d
is the inner product, a 0-d tensor); `a.matmul(b)` / `cognitive::matmul(a, b)` follows the
numpy `@` rules (vectors, batches that broadcast).

## Autograd

```cpp
tensor<float> w({1.f, 2.f}, autograd::requires_grad);   // a leaf
auto loss = (w * w).sum();
loss.backward();                    // or backward(grad_tensor), backward(retain_graph=true)
w.grad();                           // optional<tensor>, a const view of the accumulated gradient
w.zero_grad();   w.detach();   w.is_leaf();   w.grad_fn_name();
```

- Recorded: `+ - * /` (also with scalars), negation, `matmul`, `dot`, `sum`, `mean`, `max`, `min`, `abs`, `square`, `sqrt`, `exp`, `log`, `maximum`, `minimum`, `clamp`, `diag`, `copy`, and **every view**
  (transpose, permute, slice, select, reshape, expand, ...). The backward of a
  view applies the same view to a zero tensor and adds the gradient into it, so
  slices scatter, broadcasts sum, and overlapping views accumulate correctly.
- Gradients of broadcast operands are summed back to the operand's shape.
- `max()` / `min()` split the gradient evenly between tied elements; `max(dim)` /
  `min(dim)` give it to the first of them. Comparisons and logic produce `tensor<bool>`,
  which is never differentiable.
- A value used several times receives the sum of its gradients.
- Backward frees the graph; pass `retain_graph=true` to run it again.
- **No-grad guard** (per thread): `autograd::no_grad_guard`, `enable_grad_guard`,
  `autograd::no_grad(fn)`, `set_grad_enabled(bool)`.
- Writing in place to a tensor that requires grad (`fill`) is reported as a warning.

## Errors, warnings, info: the log archive

Every report is an entry of a catalog (`log/codes.hpp`): a stable code, a
severity, the exception type and the message text.

| Severity | Meaning | Effect |
| --- | --- | --- |
| `info` | worth knowing | logged (off by default) |
| `warning` | risky, goes ahead | logged |
| `error` | the call is wrong | logged, throws `std::invalid_argument` / `out_of_range` / `length_error` / `logic_error` / `runtime_error` as the entry says |
| `critical` | a library invariant is broken | logged, throws `cognitive::critical_error` (or aborts: `log::set_abort_on_critical(true)`) |

```
Cognitive Error in expand() due to shape mismatch: cannot broadcast (3,) to (4,) (size 3 vs 4 at dimension -1) [E0103]
Cognitive Warning in fill() due to writing in place to a tensor that requires grad can make its gradients wrong [W0309]
```

The format is `[Library] [Level] in [Place] due to [Reason] [code]`. Code blocks:
1xx shape/views, 2xx indexing, 3xx tensor state, 4xx operations, 5xx autograd,
6xx factories, 7xx backends, 8xx memory. Internally a report is
`log::raise<log::code::dim_out_of_range>("transpose()", dim, ndim, lo, hi)`:
the argument count and types are checked against the catalog text at compile
time, and the code decides the severity.

```cpp
cognitive::log::set_level(spdlog::level::off);       // silence
cognitive::log::set_level(spdlog::level::info);      // also info reports
cognitive::log::set_logger(my_spdlog_logger);        // redirect
```

## Thread-safety

- Elements live in a storage guarded by a reader/writer lock; reading/writing
  through any tensor or view is thread-safe.
- The tensor *handle* behaves like `std::vector`: concurrent `const` use is
  fine, mutating it needs external synchronisation. Simplest: one view per thread.
- The lock is not recursive: never hold a `read_access` and ask for a write (or
  a second read) on the same storage. Binary operations and `matmul` lock both
  operands in address order and lock a shared storage once.
- Grad mode is per thread.

## Printing

```cpp
cognitive::print_option po(3);          // or {.precision = 3, .show_shape = true}
std::cout << po << t;                   // stored in the stream, nothing global
```

For tensors the `print_option` always wins over `std::setprecision`, which
keeps working for every other value on the stream.

## Known limitations

- No `create_graph` (higher-order gradients), no reversed slices, no argmax/argmin.
- `dot` stops at 2 dimensions (use `matmul` for batches).
- Gradients are computed for floating point types only.
- LAPACK / Eigen are configured but no operation uses them yet.
- oneDNN handles `float` only, and BLAS `float` / `double`; every other type runs on the native kernels.
- In-place math (`abs_`, `clamp_`, ...) is not recorded for autograd (a warning is logged for a tensor that requires grad).
- `tensor<T>({{x}})` (one element in two braces) is ambiguous: use `tensor<T>({x})` or `from_flat`.
- In-place edits of a tensor saved for backward are not detected (no version counter).

## Changelog

**0.5.0**
- `eye(n, m, k)` with a diagonal offset, `diag(values / tensor, k)`, `diagonal(k)` view.
- BLAS used per shape: `dot`, `gemv`, `gemm` (batch x shared matrix merged into one `gemm`), `axpy`, `scal`.
- oneDNN backend: `matmul`, binary (`add sub mul div max min`) and eltwise (`abs square sqrt exp log clip`).
- Backend selection per call (`matmul<backend::blas>(a, b)`), `backend::automatic` as the default, `backend::last_used()`.
- Removed `COGNITIVE_MAX_THREADS` and `config::max_threads()`.
- Free functions for the operations (`cognitive::min(t)`, ...); `maximum`, `minimum`, `clamp`, `abs`, `sign`, `square`,
  `sqrt`, `exp`, `log` / `ln`, `floor`, `ceil`, `trunc`, `round`; in-place versions of the math functions.
- In-place view operations (`transpose_`, `reshape_`, ...).
- `is_can_arithmetic.hpp` split into `is_can_binary`, `is_can_unary`, `is_can_cast`, `is_number_like`, `is_can_math`.
