Cognitive

A header-only C++20 tensor library built for numerical computing, experimentation, research, and simulation.

Cognitive features its own tensor engine with shared-storage memory management, NumPy-style construction and views, broadcasting, mathematical operations, and reverse-mode automatic differentiation (Autograd).

Designed with extensibility and performance in mind, Cognitive supports optional computational acceleration through BLAS, oneDNN, and LAPACK, while retaining its own native execution kernels. Backend dispatch allows operations to select an appropriate implementation automatically or use an explicitly selected backend.

Cognitive is intended to be more than a tensor library. It serves as a computational playground for exploring ideas, a foundation for research and experimentation, and a platform for numerical computing and simulation.

Project Vision

Cognitive is designed to evolve into a modular computational library. Beyond its tensor engine and core operations, future development may introduce specialized modules such as:

- FFT — Fast Fourier Transform and signal processing.
- Neural Networks — Neural network building blocks and deep learning operations.
- Vision — Computer vision and image processing.
- And more — Additional computational modules as the project evolves.

These modules represent the project's long-term direction and are not necessarily available in the current release.

Highlights

- Tensor Engine — NumPy-style tensor construction, shared storage, views, indexing, slicing, and broadcasting.
- Autograd — Reverse-mode automatic differentiation with gradient tracking and no-grad execution.
- Native Kernels — Built-in implementations that work independently of external acceleration libraries.
- Accelerated Backends — Optional BLAS and oneDNN integration with automatic or explicit backend selection.
- Extensible Element Types — Operations constrained by the capabilities of their element types rather than a fixed set of numeric types.
- Modular Architecture — A foundation for future specialized computational modules.
- Developer Playground — An optional development environment for experimenting with Cognitive.

Quick Example

#include <iostream>
#include <cognitive/cognitive.hpp>

int main() {
    using cognitive::tensor;
    namespace autograd = cognitive::autograd;

    tensor<double> x({{1, 2}, {3, 4}});
    tensor<double> w({{0.5, -1}, {2, 0.25}},
                     autograd::requires_grad);

    auto loss = (x.matmul(w) * 2.0).sum();
    loss.backward();

    std::cout << *w.grad() << '\n';

    {
        autograd::no_grad_guard guard;
        auto y = x.matmul(w);
    }
}

Dependencies

Cognitive uses a combination of required and optional dependencies.

Dependency| Requirement| Purpose
C++20 Compiler| Required| Language standard
CMake >= 3.18| Required| Build configuration
spdlog >= 1.9| Required| Logging and reporting system
BLAS| Optional| Accelerated numerical operations
oneDNN| Optional| Optimized tensor operations
Eigen| Optional| Additional numerical computing dependency
LAPACK| Optional| Linear algebra routines

spdlog is the only mandatory third-party library. If it cannot be found through "find_package", CMake can download it automatically when "COGNITIVE_FETCH_SPDLOG" is enabled.

Optional backends and dependencies are only enabled when explicitly requested.

Build

Basic Build

cmake -S . -B build
cmake --build build
ctest --test-dir build

This builds Cognitive with its native implementation and required dependencies.

Build with Accelerators

cmake -S . -B build \
    -DCOGNITIVE_USE_BLAS=ON \
    -DCOGNITIVE_USE_ONEDNN=ON

cmake --build build

CMake Options

Option| Default| Meaning
"COGNITIVE_USE_BLAS"| "OFF"| Enable BLAS acceleration
"COGNITIVE_USE_LAPACK"| "OFF"| Enable LAPACK integration (implies BLAS)
"COGNITIVE_USE_ONEDNN"| "OFF"| Enable oneDNN backend
"COGNITIVE_USE_EIGEN"| "OFF"| Enable Eigen integration
"COGNITIVE_FETCH_SPDLOG"| "ON"| Download spdlog when "find_package" cannot find it
"DCOGNITIVE_BUILD_PLAYGROUND"| "OFF"| Build the developer Playground
"COGNITIVE_SANITIZER"| —| Enable "address", "undefined", or "thread" sanitizer

The Playground is a development-only target. It is intended for experimenting with the library, testing ideas, and running temporary development code. It is not required to use Cognitive as a dependency.

Developer Playground

To build the Playground:

cmake -S . -B build \
    -DDCOGNITIVE_BUILD_PLAYGROUND=ON

cmake --build build --target playground

Run it:

./build/playground/playground

The Playground is optional and can be disabled for normal library builds.

Threading

There is no thread-limit option anymore ("COGNITIVE_MAX_THREADS" and "config::max_threads()" were removed in 0.5.0).

Native kernels determine their thread usage based on available hardware resources, while external acceleration libraries manage their own thread pools.

Examples of environment variables used by external libraries:

OPENBLAS_NUM_THREADS=4
OMP_NUM_THREADS=4

---

Backends: Native First, Accelerators Optional

Everything works with the built-in native kernels. BLAS and oneDNN are optional accelerators: they are compiled in only when requested and are never required for basic functionality.

A backend is represented by a tag type, and backend-aware operations accept it as a template argument.

Tag| Meaning
"backend::automatic"| Default. Selects the best compiled-in backend that can handle the operation, otherwise native
"backend::native"| Built-in kernels; supports any compatible element type and layout
"backend::blas"| CBLAS; supports "float" and "double"
"backend::onednn"| oneDNN; supports "float"
"backend::eigen"| Eigen; supports "float" and "double" (see the Eigen Backend section for the operations)
"backend::lapack"| LAPACK; solve, inv, det and svd for "float" and "double" (see the Linear Algebra section)

Backend Selection

namespace be = cognitive::backend;

auto c = a.matmul(b);                       // automatic
auto c = cognitive::matmul<be::blas>(a, b); // strict BLAS
auto c = a.matmul<be::native>(b);           // native member form

auto s = cognitive::add<be::onednn>(x, y);

Other backend-aware operations include:

- "add"
- "subtract"
- "multiply"
- "divide"
- "maximum"
- "minimum"
- "abs"
- "square"
- "sqrt"
- "exp"
- "ln"
- "clamp"
- "dot"
- "matmul"

An explicitly selected backend is strict:

- If it is not compiled in, the operation throws "std::logic_error".
- If it cannot handle the element type or operand layout, the operation throws "std::invalid_argument".
- It never silently falls back to another backend.

"backend::last_used()" reports which backend executed the last operation on the current thread. This is useful for tests and diagnostics.

Runtime switches only affect automatic selection:

be::enable_blas(false);
be::enable_onednn(false);

BLAS Backend

BLAS is used according to the operation shape and layout.

For matrix multiplication:

- "dot" is used for "1xK . Kx1".
- "gemv" is used for matrix-vector and vector-matrix operations.
- "gemm" is used for general matrix multiplication.
- Transposes and row/column slices are passed without copying through leading dimensions.
- A batch multiplied by one shared matrix becomes one larger "gemm".

Other accelerated operations:

- "+=" and "-=" on equal shapes use "axpy".
- Scalar "*=" and "neg_()" use "scal".
- "add" and "subtract" use "copy" and "axpy".

oneDNN Backend

oneDNN supports:

- "matmul", including arbitrary strides and batches.
- Binary primitives: "add", "sub", "mul", "div", "max", "min".
- Broadcasting for binary operations.
- Element-wise primitives: "abs", "square", "sqrt", "exp", "log", "clip".

Primitives are cached per thread by shape.

Automatic dispatch selects oneDNN for sufficiently large products and large packed "float" tensors. Smaller operations may remain on native kernels because oneDNN dispatch overhead can outweigh the computational benefit.

The threshold is controlled by "backend::onednn_min_elements".

Eigen Backend

Eigen runs, for "float" and "double":

- "matmul" and "dot": 2-d, batched and broadcast, vectors, strided and expanded operands
- element-wise "add", "subtract", "multiply", "divide", "maximum", "minimum" and "pow" (maximum and minimum propagate NaN like the generic loop)
- element-wise "abs", "sign", "square", "sqrt", "exp", "ln", "floor", "ceil", "round" (half to even), "clamp", "clamp_min" and "clamp_max"
- element-wise "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "rsqrt", "reciprocal", "sigmoid", "log2" and "log10"
- "solve", "inv", "det" and "svd" (see the Linear Algebra section)
- the in-place forms of the above ("+=", "*=", "maximum_", "sqrt_", "clamp_", "pow_" and so on)

There is no Eigen kernel for "trunc", "cbrt", "exp2", "neg" and the reductions; they run on the generic loop, and "trunc<backend::eigen>" reports an error.

Operands are broadcast and packed as needed; a single-value operand is passed as a number. Automatic dispatch uses Eigen after BLAS and oneDNN, only for large packed operands ("backend::eigen_min_elements" elements, "backend::eigen_min_matmul_work" multiply-adds for matmul) and never makes a hidden copy; broadcast operands stay on the generic loop. Switch it off with "be::enable_eigen(false)". An explicit "<backend::eigen>" is strict: it reports an error if Eigen is not compiled in, the element type is not "float" or "double", or Eigen has no kernel for the operation. Enable it with "-DCOGNITIVE_USE_EIGEN=ON".

Automatic Matmul Dispatch

The automatic selection order for "matmul" is:

1. BLAS
2. oneDNN (for sufficiently large products)
3. Native

Backend Configuration

Example configuration with OpenBLAS and oneDNN:

cmake -S . -B build \
    -DCOGNITIVE_USE_BLAS=ON \
    -DBLA_VENDOR=OpenBLAS \
    -DCOGNITIVE_USE_ONEDNN=ON

Header and symbol overrides:

-DCMAKE_CXX_FLAGS='-DCOGNITIVE_CBLAS_HEADER=<mkl_cblas.h>'
-DCMAKE_CXX_FLAGS='-DCOGNITIVE_CBLAS_PREFIX=scipy_'

Native Kernel

The native matrix multiplication kernel uses an "i-k-j" loop for better vectorization and splits rows across threads for sufficiently large products.

Non-arithmetic element types use a generic dot product implementation that does not require a zero value.

---

Layout: One File, One Responsibility

Cognitive uses a modular internal header structure. Each file is designed to have a focused responsibility.

include/cognitive/
  cognitive.hpp         umbrella
  config.hpp            compile-time configuration

  core/                 shape_t, geometry, layout, slice, shape_text

  log/                  severity, codes, logger, report

  shape/                pure geometry functions:
                        validate, broadcast, views, reshape

  memory/               allocator, aligned_deleter, storage

  autograd/             mode, node, record, engine, requires_grad

  tensor/               tensor declaration and implementation:
                        constructors, factories, access, views,
                        reshape, copy, autograd_api, indexing

  ops/                  elementwise, dispatch, functors, reductions,
                        arithmetic, inplace, compare, logical,
                        extrema, clamp, unary_math, dot, matmul,
                        functional, paired_read

  backend/              tags, selection, dispatch, blas, onednn, eigen, lapack, eigen_linalg,
                        algorithms

  detail/               iterate, nested_list, random, parallel

  properties/           duck-typing concepts and type capabilities

  io/                   print_option, formatting, operator<<

Architecture Principles

Views are implemented as pure functions:

"geometry -> geometry"

They are independent of the element type. "tensor<T>" wraps these geometry operations and attaches autograd functionality.

Include Graph

Every definition header includes "tensor/declaration.hpp" plus exactly the headers it needs, never "tensor/tensor.hpp".

This prevents include cycles and allows individual headers to compile independently.

This is enforced by the CTest test "header_self_contained", which generates a translation unit for every header and verifies that it can be included independently and twice.

For normal usage, include:

#include <cognitive/cognitive.hpp>

Alternatively:

#include <cognitive/tensor/tensor.hpp>

Other headers are the internal building blocks of the library.

---

The Tensor

A tensor is a handle consisting of:

- Geometry
- Shared storage
- Graph node

Copying a tensor, like creating a view, creates another handle referencing the same storage. No elements are copied.

"copy()" performs a deep copy.

There is no separate view type.

Construction and Factories

auto a = tensor<double>::randn({3, 4});

auto z = tensor<float>::zeros({2, 3});

cognitive::random::seed(42);

Available factories include:

- "empty"
- "full"
- "zeros"
- "ones"
- "eye"
- "diag"
- "from_flat"
- "arange"
- "linspace"
- "rand"
- "randn"
- "randint"
- "*_like"

Every constructor and factory has a variant accepting "autograd::requires_grad", creating a gradient-tracking leaf.

tensor<double> x({3, 3}, autograd::requires_grad);

auto y = tensor<double>::randn(
    {3, 3},
    autograd::requires_grad
);

Integer tensors cannot require gradients and report the corresponding error.

Element Types

Any default-constructible element type can be used.

Operations are available according to the capabilities of the element type through Cognitive's duck-typing concepts.

For example:

- "tensor<std::string> + tensor<std::string>" works.
- Multiplication and "matmul" are unavailable for "std::string".

Gradient tracking requires an element type behaving like a real number, represented by "properties::fractional_number<T>".

It must support conversion to and from "long double", preserve fractional values, and provide the required arithmetic operations.

A compatible user-defined fixed-point type can therefore work with autograd just like "double".

Eye and Diag

"eye" accepts a diagonal offset, and "diag" supports both directions of NumPy-style diagonal construction and extraction.

auto i = tensor<int>::eye(3, 4, 1);

auto d = tensor<int>::diag({1, 2, 3});

auto e = tensor<int>::diag({1, 2}, -1);

auto v = tensor<double>::diag(m, 1);

m.diagonal(1).fill(7);

Views (Never Copy)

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

Views share the underlying storage.

"slice(dim, start, end)" uses strict "[start, end)" bounds. Out-of-range indices are errors.

The "slice" range overload follows NumPy-style rules: bounds are clamped and negative indices are interpreted from the end.

"expand" uses stride zero and does not allocate new memory.

"reshape" and "flatten" return views only. If the current strides do not permit the requested shape, the operation fails and suggests using a copy first:

t.copy().reshape(...);

Slice steps must be greater than or equal to one.

Indexing

Indexing uses "operator()". The "[]" operator was removed.

Indices may be negative.

a(0, -1) = 5;

double v = a(1, 2);

auto col = a(slice{}, 1);

Integer indices drop dimensions, while slices preserve them.

Element references use storage locking for individual access.

In-Place Views

Every view function has a trailing-underscore form that modifies the tensor handle itself.

t.transpose_(0, 1);

This is equivalent to:

t = t.transpose(0, 1);

Available in-place view operations:

- "transpose_"
- "permute_"
- "slice_"
- "select_"
- "unsqueeze_"
- "squeeze_"
- "expand_"
- "reshape_"
- "flatten_"
- "diagonal_"

No elements are moved, and other handles are unaffected.

If an operation fails, the original handle remains unchanged.

Const Views

A view created from a "const" tensor becomes a const view.

It remains readable but cannot be modified.

Constness is preserved through copies and further view operations.

---

Arithmetic

Cognitive supports:

- "+"
- "-"
- "*"
- "/"
- Unary "-"

All arithmetic operations support NumPy-style broadcasting.

Scalar operands are supported on either side:

auto a = x * 2;
auto b = 1 - x;
auto c = x / 2.5;

Scalars are converted to the tensor element type and treated like zero-dimensional tensors for broadcasting.

In-Place Arithmetic

x += y;
x -= y;
x *= y;
x /= y;

In-place operations accept tensors or scalars.

Tensor operands may broadcast to the target shape, but cannot enlarge the target.

They write through every handle sharing the same storage.

Writing in place to a tensor requiring gradients produces a warning.

In-place operations may use BLAS "axpy" / "scal" or oneDNN when the target is a suitable packed tensor.

---

Element-wise Math

Supported element-wise operations include:

- "abs"
- "sign"
- "square"
- "sqrt"
- "exp"
- "log"
- "floor"
- "ceil"
- "trunc"
- "round"
- "maximum"
- "minimum"
- "clamp"
- "clamp_min"
- "clamp_max"

"round" uses round-half-to-even.

"maximum" and "minimum" support two broadcastable tensors or a tensor and a scalar.

auto y = x.abs();

auto r = cognitive::maximum(x, 0.f);

auto c = x.clamp(-1.f, 1.f);

x.clamp_(-1.f, 1.f);

x.neg_().abs_().sqrt_();

"maximum(x, 0.f)" can be used as a ReLU-style operation.

NaN values propagate through maximum and minimum.

"clamp" supports scalar or tensor bounds. If "lo > hi", the result is "hi", following NumPy clipping behavior.

All operations are differentiable, with the following gradient behavior:

- "maximum" splits gradients evenly on ties.
- "sign", "floor", "ceil", "trunc", and similar operations have zero gradients.

Operations only require the capabilities they use.

For example:

- "abs" requires negation and comparison.
- "maximum" and "clamp" only require comparison.
- Other mathematical operations require fractional-number capabilities.

All supported operations accept backend selection.

auto y = cognitive::abs<backend::onednn>(x);

Power is available as a tensor or a number exponent, and with a backend:

x.pow(e);
x.pow(2.0);
cognitive::pow(2.0, x);
cognitive::pow<backend::eigen>(x, e);
x.pow_(e);
x.pow_(2.0);

Gradients follow PyTorch: "e * x^(e-1)" for the base, "x^e * ln(x)" for the exponent, each summed back to its operand's shape. It needs a fractional element type.

Trigonometric, hyperbolic and related functions are available as free functions, members and in place:

cognitive::sin(x);
x.sin();
x.sin_();
cognitive::sin<backend::eigen>(x);

The set is "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", plus "cbrt", "rsqrt" ("1 / sqrt(x)"), "reciprocal", "sigmoid", "log2", "log10" and "exp2". Angles are radians; out-of-domain inputs give NaN like "<cmath>". All have gradients.

Index and norm reductions work over everything or along a dimension, as free functions and members:

x.argmax();
x.argmin(1, true);
x.norm(2.0);
x.norm(1.0, 0);
x.length();
a.distance(b);
cognitive::norm(x, inf, 1);

"argmax" and "argmin" return an int64 tensor (flattened row-major index without a dimension; the first of equal elements wins; no gradient). "norm(p)" is the p-norm: 2 Euclidean, 1 sum of absolute values, plus or minus infinity the largest or smallest absolute value, 0 the number of nonzeros, otherwise "(sum |x|^p)^(1/p)". "length" is "norm(2)" and "distance(b, p)" is "norm(a - b, p)". Gradients follow PyTorch (0 where the norm is 0, ties split evenly for the infinity norms). These reductions have no in-place form because the shape or type changes.

Linear Algebra

"solve", "inv", "det" and the reduced "svd" work on the last two dimensions; leading dimensions are a batch:

auto x = cognitive::solve(a, b);
auto inverse = a.inv();
auto d = a.det();
auto [u, s, vh] = cognitive::svd(a);

"a.solve(b)" is "x" with "a x = b" ("b" is "n x k", or a vector for a 2-d "a"). "svd" is the reduced decomposition: "u" is "m x k", "s" has "k" values in descending order, "vh" is "k x n" with "k = min(m, n)", and "a = u * diag(s) * vh". The signs of singular vectors are not unique and differ between backends. "solve", "inv" and "det" have gradients (the backward pass of "det" needs an invertible matrix); "svd" has none. A singular matrix is an error for "solve" and "inv", and "det" of it is 0.

Backends for linear algebra:

- "backend::native": LU with partial pivoting and a Jacobi SVD, any fractional element type, always available.
- "backend::lapack": "getrf", "getrs" and "gesdd" ("float", "double"). Needs "-DCOGNITIVE_USE_LAPACK=ON"; the Fortran symbols are declared by the library, so no LAPACKE is needed. Define "COGNITIVE_LAPACK_INT" if the library uses a different integer width than "int".
- "backend::eigen": "PartialPivLU" and "BDCSVD" ("float", "double").
- "backend::automatic": LAPACK, then Eigen, for matrices of at least "backend::linalg_min_elements" entries and while "enable_lapack" and "enable_eigen" are on; otherwise native.
- "backend::blas" and "backend::onednn" report an error: neither library has linear algebra routines.

An explicit backend is strict, like everywhere else: "cognitive::solve<backend::lapack>(a, b)" reports an error if LAPACK is not compiled in or the element type is not "float" or "double". "backend::lapack" is rejected by every other operation.

The natural logarithm is available as:

x.log();
cognitive::ln(x);

"cognitive::log" is reserved for the reporting namespace.

---

Free Functions

Every operation is also available as a free function in the "cognitive::" namespace.

For example:

auto a = t.max(1);
auto b = cognitive::max(t, 1);

Both perform the same operation.

Available free functions include:

- "sum", "mean", "max", "min"
- "all", "any"
- "dot", "matmul"
- "add", "subtract", "multiply", "divide"
- "maximum", "minimum", "clamp"
- "abs", and other mathematical operations
- "transpose", "permute", "select"
- "unsqueeze", "squeeze", "expand"
- "reshape", "flatten", "diagonal"
- "copy", "detach"
- "eye<T>(n)", "diag(v, k)"

The "slice" range remains a separate type because "cognitive::slice" is used to describe slice ranges.

"max" and "min" are reduction operations. Use "maximum" and "minimum" for element-wise pair operations.

---

Comparisons and Boolean Logic

Comparisons are element-wise and return "tensor<bool>".

Supported operators:

- "=="
- "!="
- "<"
- ">"
- "<="
- ">="

Operands can be tensors or scalars.

Scalar comparison preserves the scalar's value and does not truncate it to the tensor element type.

For example, "tensor<int> < 2.5" compares against "2.5", not "2".

Logical Operations

Supported logical operators:

- "!"
- "&&"
- "||"
- "&"
- "|"
- "^"

"!", "&&", and "||" operate on the truth value of each element. Both sides of logical binary operations are always evaluated.

Bitwise operators preserve the element type.

A tensor does not provide "operator bool". Use reductions instead:

auto mask = (x > 0) && (x < 10);

if ((x == y).all()) {
    // ...
}

bool any_big = (x > 100).any();

auto per_row = (x > 0).all(1);

"all()" returns "true" for an empty tensor, while "any()" returns "false".

Dimension-based reductions also support "keepdim".

---

Reductions

Supported reductions:

- "sum"
- "mean"
- "max"
- "min"

Without a dimension argument, reductions return a zero-dimensional tensor.

Dimension-based forms:

a.sum(dim, keepdim);
a.mean(dim, keepdim);
a.max(dim, keepdim);
a.min(dim, keepdim);

"max" and "min" require only the comparison capability "T < T".

An empty input to "max" or "min" produces an error.

For integer tensors, "mean" follows integer division semantics.

Dot and Matmul

"dot" follows NumPy-style dot behavior up to two dimensions.

A one-dimensional dot product returns a zero-dimensional tensor.

"matmul" follows NumPy "@" rules, supporting vectors and broadcastable batches.

auto result = a.dot(b);

auto product = a.matmul(b);

---

Autograd

Cognitive provides reverse-mode automatic differentiation.

A tensor can be marked for gradient tracking using "autograd::requires_grad".

tensor<float> w(
    {1.f, 2.f},
    autograd::requires_grad
);

auto loss = (w * w).sum();

loss.backward();

w.grad();

w.zero_grad();
w.detach();

w.is_leaf();
w.grad_fn_name();

"grad()" returns an optional tensor representing the accumulated gradient. It is exposed as a const view.

Recorded Operations

The following operations are currently recorded:

- Arithmetic: "+", "-", "*", "/"
- Scalar arithmetic
- Negation
- "matmul"
- "dot"
- "sum"
- "mean"
- "max"
- "min"
- "abs"
- "square"
- "sqrt"
- "exp"
- "log"
- "maximum"
- "minimum"
- "clamp"
- "diag"
- "copy"
- Every supported view operation

View Gradients

Views participate in autograd.

The backward implementation applies the corresponding view operation to a zero tensor and accumulates the gradient into it.

This means:

- Slices scatter gradients back to their original positions.
- Broadcasted dimensions sum gradients back to the original