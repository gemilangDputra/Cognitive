# Cognitive

A header-only **C++20 platform** for numerical computing, experimentation, and simulation.

At its core is a tensor engine with shared-storage memory, NumPy-style construction and views, broadcasting, and reverse-mode automatic differentiation (Autograd). On this foundation, Cognitive grows into domain modules such as `cognitive_vision` and `cognitive_learn`.

Performance comes from optional backends (**BLAS**, **oneDNN**, **Eigen**, **LAPACK**), while the native kernels remain the default. Backend dispatch selects an implementation automatically or uses one you choose explicitly.

## Table of Contents

- [Project Vision](#project-vision)
- [Get Started](#get-started)
- [Cognitive Vision](include/cognitive_vision/README.md)
- [Cognitive Learn](include/cognitive_learn/README.md)
- [Highlights](#highlights)
- [Quick Example](#quick-example)
- [Dependencies](#dependencies)
- [Build](#build)
  - [Build Scripts (build.sh, build.bat)](BUILD.md)
- [Backends: Native First, Accelerators Optional](#backends-native-first-accelerators-optional)
- [Layout: One File, One Responsibility](#layout-one-file-one-responsibility)
- [Save and Load](#save-and-load)
- [The Tensor](#the-tensor)
- [Arithmetic](#arithmetic)
- [Element-wise Math](#element-wise-math)
- [Linear Algebra](#linear-algebra)
- [Free Functions](#free-functions)
- [Comparisons and Boolean Logic](#comparisons-and-boolean-logic)
- [Reductions](#reductions)
- [Autograd](#autograd)

---

## Project Vision

Cognitive is designed to evolve into a family of modular computational libraries. Beyond its tensor engine and core operations, the following modules are already being designed:

| Module | Scope |
| --- | --- |
| [**Cognitive Vision**](include/cognitive_vision/README.md) | Computer vision and image processing, including reading and writing video (FFmpeg) |
| [**Cognitive Learn**](include/cognitive_learn/README.md) | Neural network layers, losses, optimizers, a training loop, and text tokenization (experimental) |
| **Cognitive Wave** | Signal processing, including the Fast Fourier Transform (FFT) |
| **Cognitive Lab** | Scientific computing, experimentation, and research tooling |
| **Cognitive Geo** | Geometric and geospatial computation |
| **Cognitive Playground** | An interactive, notebook-style environment (similar to Jupyter) for running and exploring Cognitive code |

> Cognitive Vision and Cognitive Learn are available in the current release, enabled through their CMake options. Cognitive Learn is experimental. The other modules represent the project's long-term direction and are in the design stage.

## Highlights

- **Tensor Engine**: NumPy-style tensor construction, shared storage, views, indexing, slicing, and broadcasting.
- **Autograd**: Reverse-mode automatic differentiation with gradient tracking and no-grad execution.
- **Native Kernels**: Built-in implementations that work independently of external acceleration libraries.
- **Accelerated Backends**: Optional BLAS and oneDNN integration with automatic or explicit backend selection.
- **Extensible Element Types**: Operations constrained by the capabilities of their element types rather than a fixed set of numeric types.
- **Modular Architecture**: A foundation for future specialized computational modules.
- **Developer Playground**: An optional development environment for experimenting with Cognitive.

## Get Started

This section takes you from an empty checkout to a running program. It assumes a C++20 compiler, CMake 3.18 or newer, and spdlog (see [Dependencies](#dependencies)).

### 1. Build

From the root of the repository:

```bash
cmake -S . -B build
cmake --build build
```

To build the optional modules too, add their options at configure time:

```bash
cmake -S . -B build -DCOGNITIVE_USE_VISION=ON -DCOGNITIVE_USE_LEARN=ON
cmake --build build
```

The [build script](BUILD.md) does the same with fewer flags, for example `./build.sh --release --use-dependency learn`.

### 2. Run the tests

```bash
ctest --test-dir build --output-on-failure
```

`test_version` is known to fail until its expected version string is updated to match `version.hpp`. Every other test should pass.

### 3. Write your first program

Save this as `first.cpp`. It builds a small computation, asks for the gradient of its result, and shows that `no_grad` records nothing:

```cpp
#include <iostream>
#include <cognitive/cognitive.hpp>

int main() {
    using cognitive::tensor;
    namespace autograd = cognitive::autograd;

    // A tensor that tracks gradients, and a computation on it.
    tensor<double> w({{0.5, -1.0}, {2.0, 0.25}}, autograd::requires_grad);
    tensor<double> x({{1.0, 2.0}, {3.0, 4.0}});

    auto loss = (x.matmul(w) * 2.0).sum();
    loss.backward();
    std::cout << "loss = " << loss.item() << '\n';
    std::cout << "dloss/dw =\n" << *w.grad() << '\n';

    // No graph is recorded inside no_grad.
    {
        autograd::no_grad_guard guard;
        auto y = x.matmul(w);
        std::cout << "requires_grad inside no_grad: " << std::boolalpha << y.requires_grad() << '\n';
    }
}
```

Output:

```text
loss = 23
dloss/dw =
tensor([[ 8.,  8.],
        [12., 12.]])
requires_grad inside no_grad: false
```

Read it in three steps:

1. `requires_grad` marks `w` as a leaf whose gradient we want. `x` does not need one.
2. `loss` is a scalar built from `w`. `backward()` fills `w.grad()` with `d loss / d w`.
3. The gradient is `[[8, 8], [12, 12]]`. Row `i` equals twice the sum of column `i` of `x` (column sums 4 and 6), so every entry in a row is the same.

To compile it with CMake, link your target against the library:

```cmake
add_executable(first first.cpp)
target_link_libraries(first PRIVATE cognitive::cognitive)
```

### 4. Train a small network

Once the learn module is enabled, [Cognitive Learn](include/cognitive_learn/README.md#quick-start) has a complete example. It trains a five-class classifier to about 99.6% accuracy on synthetic data, and it explains each step.

### Where to go next

- [Quick Example](#quick-example) and [The Tensor](#the-tensor) for the tensor API.
- [Autograd](#autograd) for how gradients are recorded and propagated.
- [Cognitive Learn](include/cognitive_learn/README.md) for layers, losses, optimizers and the trainer.
- [Cognitive Vision](include/cognitive_vision/README.md) for image and video input and output.
- [BUILD.md](BUILD.md) for every build option and the build script.

## Quick Example

```cpp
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
```

## Dependencies

Cognitive uses a combination of required and optional dependencies.

| Dependency | Requirement | Purpose |
| --- | --- | --- |
| C++20 compiler | Required | Language standard |
| CMake >= 3.18 | Required | Build configuration |
| spdlog >= 1.9 | Required | Logging and reporting system |
| BLAS | Optional | Accelerated numerical operations |
| oneDNN | Optional | Optimized tensor operations |
| Eigen | Optional | Additional numerical computing dependency |
| LAPACK | Optional | Linear algebra routines |
| FFmpeg | Optional (Vision) | Reading and writing video files |
| stb_image | Optional (Vision) | Loading and saving image files |

`spdlog` is the only mandatory third-party library. If it is not on the system, configure with `-DCOGNITIVE_TRY_INSTALL_SPDLOG=ON` (package manager) or `-DCOGNITIVE_FORCE_INSTALL_SPDLOG=ON` (clone and build); without either, configuring stops with a fatal error that says so.

Optional backends and dependencies are only enabled when explicitly requested.

## Build

### Basic Build

```bash
cmake -S . -B build
cmake --build build
ctest --test-dir build
```

This builds Cognitive with its native implementation and required dependencies.

### Build Script

On Linux and macOS `build.sh`, and on Windows `build.bat`, wrap the CMake steps above: it configures into `build/Release` or `build/Debug`, installs or builds missing dependencies on request, and then builds. Examples:

```bash
./build.sh --release --try-install blas,eigen
./build.sh --debug --generator Ninja --use-dependency vision --try-install ffmpeg,stb_image
```

All options are described in [BUILD.md](BUILD.md), which also covers the script's behavior and its limits.

### Build with Accelerators

```bash
cmake -S . -B build \
    -DCOGNITIVE_USE_BLAS=ON \
    -DCOGNITIVE_USE_ONEDNN=ON

cmake --build build
```

### Build with Vision (Images and Video)

```bash
cmake -S . -B build \
    -DCOGNITIVE_USE_VISION=ON \
    -DCOGNITIVE_TRY_INSTALL_FFMPEG=ON

cmake --build build
```

Video reading and writing (`save_video`, `load_video`, `video_writer`) needs FFmpeg with the codecs you plan to use. `mpeg4` and `mjpeg` are usually built in; `libx264` and `libx265` depend on how FFmpeg was compiled. See [cognitive_vision](include/cognitive_vision/README.md).

### Build with Wave (Signals and Audio)

```bash
cmake -S . -B build -DCOGNITIVE_USE_WAVE=ON
cmake --build build
```

Needs libsndfile (`-DCOGNITIVE_TRY_INSTALL_SNDFILE=ON` installs it). See [cognitive_wave](include/cognitive_wave/README.md).

### CMake Options

| Option | Default | Meaning |
| --- | --- | --- |
| `COGNITIVE_USE_BLAS` | `OFF` | Enable BLAS acceleration |
| `COGNITIVE_USE_LAPACK` | `OFF` | Enable LAPACK integration (implies BLAS) |
| `COGNITIVE_USE_ONEDNN` | `OFF` | Enable the oneDNN backend |
| `COGNITIVE_USE_EIGEN` | `OFF` | Enable Eigen integration |
| `COGNITIVE_USE_VISION` | `OFF` | Build [`cognitive_vision`](include/cognitive_vision/README.md) (images and video); headers are `<cognitive_vision/cognitive_vision.hpp>` |
| `COGNITIVE_USE_WAVE` | `OFF` | Build [`cognitive_wave`](include/cognitive_wave/README.md) (signals and audio files); needs libsndfile |
| `COGNITIVE_TRY_INSTALL_<NAME>` / `_ALL` | `OFF` | Install a missing dependency (`SPDLOG`, `EIGEN`, `BLAS`, `LAPACK`, `ONEDNN`, `FFMPEG`, `STB_IMAGE`, `SNDFILE`) with the package manager, into `libraries/` only (never system wide) |
| `COGNITIVE_FORCE_INSTALL_<NAME>` / `_ALL` | `OFF` (`ON` for stb_image) | Clone and build a missing dependency from source; large libraries (BLAS, LAPACK, oneDNN, ffmpeg) work too but warn first because it can take long |
| `COGNITIVE_<NAME>_ROOT` | none | Use your own copy of a dependency; nothing is searched or installed for it |
| `COGNITIVE_DEPENDENCY_DIR` | `libraries/` | Where installed or built dependencies go |
| `COGNITIVE_BUILD_TESTS` | `ON` top-level | Build the test suite |
| `COGNITIVE_BUILD_EXAMPLES` | `ON` top-level | Build the examples |
| `COGNITIVE_BUILD_PLAYGROUND` | `ON` top-level | Build the developer Playground |
| `COGNITIVE_BUILD_VISION_TESTS` | `ON` top-level | Build the vision tests (`tests_vision/`, separate from `tests/`); only when `COGNITIVE_USE_VISION` is ON |
| `COGNITIVE_BUILD_VISION_EXAMPLES` | `ON` top-level | Build the vision examples (`examples_vision/`, separate from `examples/`); only when `COGNITIVE_USE_VISION` is ON |
| `COGNITIVE_BUILD_LEARN_TESTS` | `ON` top-level | Build the learn tests (`tests_learn/`, separate from `tests/`); only when `COGNITIVE_USE_LEARN` is ON |
| `COGNITIVE_BUILD_WAVE_TESTS` / `_EXAMPLES` | `ON` top-level | Build `tests_wave/` / `examples_wave/`; only when `COGNITIVE_USE_WAVE` is ON |
| `COGNITIVE_SANITIZER` | none | Enable the `address`, `undefined`, or `thread` sanitizer |
| `COGNITIVE_VERBOSE` | `ON` top-level | Print informational configure messages |

When Cognitive is added to another project with `add_subdirectory()` or `FetchContent`, tests, examples and verbose output are off by default.

Every directory in `include/` is a module. `include/cognitive/` is the main module and is always on; any other one, such as `include/cognitive_vision/`, holds its own headers, `src/` and `CMakeLists.txt`, and its compiled library (`cognitive_vision`) exists only when you switch it on at configure time. `<cognitive/config.hpp>` records what is on (`COGNITIVE_HAS_VISION`).

The CMake code is split into managers and one-file plug-ins for backends, dependencies and modules. See [cmake/README.md](cmake/README.md) for the layout and for how to add a backend or a module.

### Developer Playground

The Playground is a development-only target. It is intended for experimenting with the library, testing ideas, and running temporary development code. It is not required to use Cognitive as a dependency, and it can be disabled for normal library builds.

Build it:

```bash
cmake -S . -B build \
    -DCOGNITIVE_BUILD_PLAYGROUND=ON

cmake --build build --target playground
```

Run it:

```bash
./build/playground/playground
```

### Threading

There is no thread-limit option anymore (`COGNITIVE_MAX_THREADS` and `config::max_threads()` were removed in 0.5.0).

Native kernels determine their thread usage based on available hardware resources, while external acceleration libraries manage their own thread pools.

Examples of environment variables used by external libraries:

```bash
OPENBLAS_NUM_THREADS=4
OMP_NUM_THREADS=4
```

---

## Backends: Native First, Accelerators Optional

Everything works with the built-in native kernels. BLAS and oneDNN are optional accelerators: they are compiled in only when requested and are never required for basic functionality.

A backend is represented by a tag type, and backend-aware operations accept it as a template argument.

| Tag | Meaning |
| --- | --- |
| `backend::automatic` | Default. Selects the best compiled-in backend that can handle the operation, otherwise native |
| `backend::native` | Built-in kernels; supports any compatible element type and layout |
| `backend::blas` | CBLAS; supports `float` and `double`. Convolution runs as im2col + `gemm` |
| `backend::onednn` | oneDNN; supports `float`. Includes convolution (forward and backward) |
| `backend::eigen` | Eigen; supports `float` and `double` (see [Eigen Backend](#eigen-backend)); no convolution |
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
- **Trigonometric and related functions**: `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`, `rsqrt`, `reciprocal`, `sigmoid`, `log2` and `log10`.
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

### Convolution

`conv1d`, `conv2d` and `conv3d` belong to the `cognitive_learn` module (`#include <cognitive_learn/functional/convolution.hpp>`, `-DCOGNITIVE_USE_LEARN=ON`). They are operations with stride, zero padding, dilation, groups, an optional bias, and autograd for the input, the weight and the bias. Like the deep-learning libraries, "convolution" is cross-correlation: the kernel is not flipped.

```cpp
#include <cognitive/cognitive.hpp>
using namespace cognitive;

auto x = tensor<float>::randn({8, 3, 32, 32});          // {N, C_in, H, W}; {C_in, H, W} works too
auto w = tensor<float>::randn({16, 3, 3, 3});           // {C_out, C_in / groups, KH, KW}
auto b = tensor<float>::zeros({16});                    // {C_out}, optional

auto y = conv2d(x, w);                                              // {8, 16, 30, 30}
auto z = conv2d(x, w, b, {.stride = {2, 2}, .padding = {1, 1}});    // {8, 16, 16, 16}
auto d = conv2d(x, w, {.dilation = {2, 2}});                        // options without a bias
auto o = conv2d<backend::onednn>(x, w, b);                          // a named backend (strict)
```

The options are `conv_options<D>` (`conv1d_options`, `conv2d_options`, `conv3d_options`): `stride`, `padding` and `dilation` hold one value per spatial dimension, `groups` is one number (`groups == C_in == C_out` is a depthwise convolution). The output extent is `(in + 2·padding − dilation·(kernel − 1) − 1) / stride + 1`. Wrong ranks, channel counts, groups, stride or dilation below 1, and a padded input smaller than the dilated kernel are reported with codes 420–426.

Backend selection works as for `matmul`, for the forward pass and for both gradients:

| Selector | Convolution |
|---|---|
| `backend::automatic` | oneDNN for `float`, then BLAS for `float` and `double` (each only when compiled in, enabled and the problem has at least `backend::onednn_min_conv_work` / `backend::blas_min_conv_work` multiply-adds), then native |
| `backend::native` | Direct kernels, parallel over output channels; any element type with `+` and `*` |
| `backend::blas` | im2col + one `gemm` per sample and group (`float`, `double`); needs memory for the unfolded input |
| `backend::onednn` | oneDNN convolution with its preferred memory format (`float`); primitives are cached per thread and shape |
| `backend::eigen`, `backend::lapack` | Report an error: they have no convolution |

`backend::enable_onednn(false)` and `backend::enable_blas(false)` steer `automatic` at run time, and `backend::last_used()` tells which backend ran. The gradients are plain tensors: the backward pass of a convolution is not itself differentiable.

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

include/cognitive_learn/
  functional/           public operations; *_plan.hpp holds options and shape rules
  kernel/{impl,native,blas,onednn,dispatch}/
  activation/  nn/  loss/  optimizer/  text/
```

`ops/arithmetic.hpp`, `functional/rnn.hpp`, `functional/transformer.hpp` and a few other headers still hold their implementation.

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
