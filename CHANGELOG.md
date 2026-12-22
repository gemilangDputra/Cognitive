## [Unreleased]

The project version is now 1.0.0 (`project(cognitive VERSION 1.0.0)` in `CMakeLists.txt`, and `test_version`).

### Added
- `save` and `load<T>`: tensors to and from `.cten` files and streams (new `cognitive/io/` headers `binary`, `codec`, `codec_builtin`, `cten`, `save`, `load`).
  - `cognitive::save(t, "weights")` writes `weights.cten`; `cognitive::load<float>("weights")` reads it. `.cten` is added unless the name already ends with it. Both also take a binary `std::ostream` / `std::istream`, so several tensors can follow each other in one stream.
  - File layout, all little-endian: magic number `43 54 45 4E` ("CTEN"), format version, flags, element type name, rank, shape, size of the data, then the elements flat in row-major order. Views, slices and column-major tensors save by their logical content.
  - `load<T>` takes an optional memory layout (`load<float>(file, layout::column_major)`) and `autograd::requires_grad`. The result owns its storage. Gradients are not saved.
  - `io::inspect(file)` reads the header only: element type, shape, size of the data.
  - The element type must have an `io::codec<T>`: a trait with `name`, `encode` and `decode` (and an optional `fixed_size`). `bool`, the integers and `float` / `double` have one, with exact bits for floating point. A type without one does not compile. `io::writer` and `io::reader` write and read little-endian bytes for a codec.
  - `load<T>` refuses a file whose element type name differs from `codec<T>::name` (`std::invalid_argument`), and a missing, damaged, cut-short, non-cten or newer-version file raises `std::runtime_error`.
  - Error codes 1101–1107: cannot open, write failed, bad magic number, unsupported version, truncated data, damaged data, element type mismatch.
- `cat` and `stack`, joining tensors along an existing dimension and along a new one.
  - Free functions: `cognitive::cat({a, b}, 1)`, `cognitive::stack(parts, 0)`. They take a braced list, a `std::vector` or a `std::span`.
  - Members: `a.cat(b, 1)`, `a.stack({b, c}, 0)`.
  - In-place: `a.cat_(b, 0)`, `a.stack_(b, 0)`. The handle becomes the result, and other handles on the old storage are unaffected.
  - The result has its own storage. The inputs can be views, non-contiguous, or in column-major layout.
  - Autograd: each input receives its slice of the output gradient. Inputs that need no gradient receive none.
- In-place `broadcast_to_`, `as_const_`, and `detach_`.
- `autograd::record` overload that takes a `std::span` of inputs, so an operation can take a number of inputs known only at run time. The existing `std::array` form still works.
- `autograd::needs_graph` for a list of tensors.
- Error codes 119–122 for joins: empty list, 0-d input, rank mismatch, and shape mismatch.
- `conv1d`, `conv2d` and `conv3d` (`ops/conv.hpp`): convolution with stride, zero padding, dilation, groups, an optional bias and autograd.
  - Shapes: input `{N, C_in, ...}` or `{C_in, ...}`, weight `{C_out, C_in / groups, kernel...}`, bias `{C_out}`. Without a batch dimension the output has none either. "Convolution" is cross-correlation: the kernel is not flipped.
  - Calls: `conv2d(x, w)`, `conv2d(x, w, bias)`, `conv2d(x, w, opts)`, `conv2d(x, w, bias, opts)`, with `opts` a `conv_options<D>` (`conv1d_options`, `conv2d_options`, `conv3d_options`) such as `{.stride = {2, 2}, .padding = {1, 1}, .dilation = {1, 1}, .groups = 1}`.
  - Backend selector: `conv2d<backend::onednn>(x, w, bias)`, like `matmul`. It applies to the forward pass and to both gradients.
    - `native`: direct kernels, parallel over output channels, any element type with `+` and `*`.
    - `blas`: im2col + one `gemm` per sample and group (`float`, `double`).
    - `onednn`: oneDNN convolution, forward and backward data / weights (`float`). It lets oneDNN pick its memory format and reorders only when needed; primitives are cached per thread and shape.
    - `eigen`, `lapack`: report an error, because they have no convolution.
    - `automatic` (default): oneDNN for `float`, then BLAS for `float` and `double`, then native. An accelerator is used only when compiled in, enabled, and the problem has at least `backend::onednn_min_conv_work` / `backend::blas_min_conv_work` (2^16) multiply-adds. When oneDNN has no implementation for a call, `automatic` continues with BLAS or native.
  - `enable_onednn(false)` / `enable_blas(false)` steer `automatic` at run time, and `backend::last_used()` reports the backend of the last convolution.
  - Autograd: gradients of the input, the weight and the bias, each only when requested. The gradients are plain tensors: the backward pass is not differentiable (no second derivative).
  - Non-contiguous inputs and weights are accepted; they are packed once. Empty batches give an empty output.
  - Rough timing on one core, `conv2d` of `{8, 32, 64, 64}` by `{64, 32, 3, 3}` with padding 1, `float`: native 262 ms, BLAS 18 ms, oneDNN 11 ms.
- oneDNN support for convolution (`backend/conv_onednn.hpp`) and a BLAS im2col path (`backend/conv_blas.hpp`); the dispatcher is `backend/conv_dispatch.hpp` and the native kernels are `ops/conv_native.hpp`.
- Error codes 420–426 for convolutions: wrong input rank, wrong weight shape, invalid `groups`, channel mismatch, stride or dilation below 1, wrong bias shape, and a padded input smaller than the dilated kernel.
- `properties::numeric_traits<T>` (`properties/numeric_traits.hpp`), with the helpers `properties::is_nan(x)` and `properties::epsilon<T>()`: the two facts about an element type that operators cannot show, "can it hold a NaN?" and "what is its machine epsilon?".
  - For a type with a `std::numeric_limits` specialization they follow it. For any other type, `is_nan` asks the type (`!(x == x)`, and `false` when there is no `==`) and `epsilon` is measured with `+`, `*`, `/` and `==`.
  - To state the facts directly, specialize `numeric_traits<T>` deriving from `default_numeric_traits<T>` and override only what differs.

### Changed
- NaN handling and epsilon no longer read `std::numeric_limits<T>` directly. A user-defined number without a `numeric_limits` specialization used to get no NaN propagation (`maximum`, `minimum`, `sign`, `relu`, `argmax` / `argmin` and `max` / `min` scans) and an epsilon of 0 (`svd` tolerances, `binary_cross_entropy` clamp). It now behaves like the built-in types. Built-in types behave exactly as before.
- The comment of `properties/is_number_like.hpp` now says what is true: no concept or `requires` clause asks `std::is_arithmetic` / `std::is_floating_point`, while `if constexpr` fast paths for the built-in types remain inside functions, each with a generic path for every other type.

### Build
- `--sanitizer <list>` in `build.sh` and `build.bat`: builds the tests and examples with `address`, `thread` or `undefined` (comma-separated, e.g. `--sanitizer address,undefined`). Each sanitizer build goes to its own folder (`build/Debug-address+undefined`).
- `COGNITIVE_SANITIZER` takes a comma-separated list. `address,thread` is refused at configure time, and so is any unknown name. Before, only one sanitizer could be given.
- `build.bat`: the `--help` text lists `--sanitizer`.
- `BUILD.md`: describes `--sanitizer`, the sanitizer build folders, and the Windows runtime DLL requirement.

### Fixed
- `tensor/join.hpp` includes the tensor definitions it uses (`constructors`, `factories`, `views`, `copy`), so it links on its own. Before, `tensor_join.cpp` (the standalone check) failed to link when `join.hpp` was the first cognitive header.

### Tests
- `near` is renamed `is_near` in the tests, because the name collided with `Definition`.
- New `test_io`: the exact bytes of a file, round trips of every built-in type (special floating-point values bit for bit, scalars, empty and large tensors), views and layouts, files and streams, a custom codec, a wrong element type, and every cut-short prefix of a file. Standalone checks `tests/standalone/io_save.cpp` and `io_load.cpp`.
- New `test_join`: values, layouts, view inputs, errors, gradients (including repeated and empty inputs), `no_grad`, and in-place forms.
- New standalone check `tests/standalone/tensor_join.cpp`.
- New `test_conv`: `conv1d`, `conv2d` and `conv3d` against a direct reference (stride, padding, dilation, groups, depthwise, with and without bias, batched and not), every compiled-in backend against native, gradients against finite differences in all three dimensionalities, `float` gradients of oneDNN and BLAS against native, run-time switches, non-contiguous and shared-storage operands, errors, `no_grad`.
- New standalone check `tests/standalone/ops_conv.cpp`.
- New `test_numeric_traits`: built-in types against `numeric_limits`, a float wrapper without a `numeric_limits` specialization (NaN detection, measured epsilon, NaN propagation through `maximum` / `minimum`), a type without `==`, and an explicit specialization.

### Learn (experimental)
- `save` and `load` for optimizers (`.copt` files), on `optimizer_base`, so `sgd`, `adam` and `rmsprop` have them: `opt.save("adam")` writes `adam.copt`, `opt.load("adam")` restores it into an optimizer that has the same parameters added in the same order. Both also take a binary stream.
  - The file is made like a `.cten` file: magic number `43 4F 50 54` ("COPT"), format version, flags, then metadata, then data. The metadata says which optimizer it is (`"sgd"`, `"adam"`, `"rmsprop"`), the element type, the hyperparameters by name (`learning_rate`, `momentum`, `beta1`, ...) and the number of parameters. The data is the state of each parameter as named tensors, each a complete `.cten` record: `velocity` (`sgd` with momentum), `m`, `v`, `b1_pow`, `b2_pow` (`adam`), `square_avg` (`rmsprop`). The parameters are not saved.
  - Loading replaces the hyperparameters of the optimizer with those of the file, and refuses a file of another optimizer kind, another element type, another number of parameters, or a state whose shape does not fit (`std::invalid_argument`). It reads and checks everything before changing anything, so a refused or damaged file leaves the optimizer as it was.
  - `optimizer::inspect_copt(file)` reads the header only. Header functions and constants are in `optimizer/copt.hpp`.
  - A derived optimizer supports it with `kind`, `visit_config`, `export_state` and `import_state`.
  - Error codes 1108 (`io_optimizer`, wrong kind of optimizer) and 1109 (`io_mismatch`, the file does not fit this optimizer).
  - `io_magic` now names the kind of file it expected ("is not a cten file", "is not a copt file"), and `io::read_exact`, `read_uint`, `read_string` and `read_magic` are public helpers in `cognitive/io/cten.hpp`.
- New learn test `optimizer_io`.
- `nn::batch_layout` (`nn/layout.hpp`): where the batch dimension sits, `columns` (samples are columns, `{features, N}`; the default and the previous behaviour) or `batch_first` (`{N, features...}`).
  - `nn::linear<T>(in, out, layout = columns)`: with `batch_first` it computes `x Wᵀ + b` on `{N, in}` (or `{in}`) and the bias is `{out}`. The weight is `{out, in}` in both layouts.
  - `nn::trainer(model, loss, optimizer, layout = columns)`: with `batch_first` a sample is `input {features...}` (no batch dimension, e.g. `{C, H, W}`) and `target {classes}`, and a mini-batch is stacked along a new dimension 0 into `{N, features...}` and `{N, classes}`. `predict` takes one sample without a batch dimension. The loss then sees `{N, classes}`, so the default class dimension -1 is the right one. `trainer::layout()` reports it.
  - The layout is an argument of each layer and of the trainer that depend on it. It is not checked across them.
- `nn::flatten<T>` (`nn/layers/flatten.hpp`): merges every dimension after the batch, `{N, C, H, W}` -> `{N, C·H·W}`, so a convolution can feed `nn::linear`.
- `nn::conv_layer<D, T>` (`nn/layers/conv_nd.hpp`) with the aliases `nn::conv1d<T>`, `nn::conv2d<T>` and `nn::conv3d<T>`: `(in, out, kernel, stride = 1, padding = 0, dilation = 1, groups = 1)`, with one value for every dimension or one per dimension (`{3, 5}`).
  - Weight `{out, in / groups, kernel...}`, bias `{out}`, initialised like the other layers (`randn / sqrt(fan_in)`, zero bias). The same shapes the core `conv1d` / `conv2d` / `conv3d` take, so a layer is a thin owner of the two parameters around that op and runs on oneDNN, BLAS or native.
  - They report kernel 0, stride 0 and invalid groups at construction, and the core codes 420–426 at run time.
  - They work in `batch_first`: input `{C_in, ...}` or `{N, C_in, ...}`. Train them with `trainer(..., batch_layout::batch_first)`.
- Error codes 1023–1028 were reserved for a separate conv1d layer. `conv_kernel` (1023) and `conv_stride` (1027) are used by the convolution layers; the others (1024–1026, 1028) are not used.

- `learn::functional` (`cognitive_learn/functional/`): plain functions `embedding`, `dropout`, `layer_norm`, `batch_norm` and `flatten`, plus the activations repeated in the namespace. `functional.hpp` includes them all; each header compiles on its own.
  - `embedding(ids, weight, padding_idx)`: ids of any number type; gradient to the weight only, repeated ids add up, the padding row gets none.
  - `dropout(x, p, training)`: mask from the library random engine, kept values scaled by `1 / (1 - p)`.
  - `layer_norm(x, normalized_shape, [weight, bias,] eps)` over the last dimensions, and `batch_norm(x, running_mean, running_var, [weight, bias,] training, momentum, eps, channel_dim)` with in-place running statistics.
- New layers on `nn::module`: `nn::embedding`, `nn::dropout`, `nn::layer_norm` and `nn::batch_norm` (`nn/layers/`), each calling the matching function. `nn::layer_norm` and `nn::batch_norm` take a `batch_layout`.
- `nn::flatten<T>(start_dim = 1, end_dim = -1)`: the merged range can now be chosen; the default behaves as before.
- Backend selector for the convolution layers: `nn::conv_layer<D, T, B = backend::automatic>`, `nn::conv1d<T, B>`, `nn::conv2d<T, B>`, `nn::conv3d<T, B>`. It applies to the forward pass and both gradients and is strict like the core ops. The old spellings keep working.
- Training and evaluation modes: `module::train(bool)`, `eval()`, `training()`; `sequential` passes them on; the trainer uses training mode in `fit` / `update` and evaluation mode in `predict` / `evaluate`, and restores the previous mode.
- Error codes 1029–1040: embedding weight, index and value, dropout probability, normalized shape, norm parameter shape, eps, momentum, batch norm rank, channels and batch size, and layer norm layout.
- `build.bat`: the Windows version of `build.sh` with the same options, and `.gitattributes` so it keeps CRLF line endings.
- `functional::embedding` (and so `nn::embedding::lookup`) takes ids of any number-like type, not only the built-in arithmetic types: the constraint is `properties::number_like` (not `bool`) instead of `std::is_arithmetic_v`. A user-defined id is judged by its value, through `long double`, with the same errors for a non-whole value (1031) and an index out of range (1030). Built-in id types take the same code path as before.
- `optimizer::is_optimizer` now checks behaviour: `value_type`, `config_type`, `add_param`, `step` and `zero_grad`. It no longer requires deriving from `optimizer_base`, which makes it agree with the trainer's `optimizer_like`. The old, stricter question is the new concept `optimizer::built_on_optimizer_base`, for code that needs the base's `save` and `load`. `sgd`, `adam` and `rmsprop` satisfy both.
- `functional::conv1d`, `conv2d` and `conv3d` (`functional/conv.hpp`): convolution as a plain function, the functional form of `nn::conv1d`, `nn::conv2d` and `nn::conv3d`.
  - `F::conv2d(x, w)`, `F::conv2d(x, w, bias)`, `F::conv2d(x, w, bias, stride, padding, dilation, groups)`: `stride`, `padding` and `dilation` are one number used in every spatial dimension, and every argument after the weight (or bias) has a default. For one value per dimension there are overloads that take a `conv_options<D>`: `F::conv2d(x, w, bias, {.stride = {2, 1}, .padding = {1, 0}})`.
  - The first template argument is the backend selector, `F::conv2d<backend::native>(x, w, bias)`, strict like the core op and `automatic` by default.
  - Same shapes, error codes 420–426 and gradients as the core `cognitive::conv1d` / `conv2d` / `conv3d` (the backward pass is not differentiable). The caller owns the weight and the bias.
  - `functional.hpp` includes it. `nn::conv_layer` (and so `nn::conv1d` / `conv2d` / `conv3d`) now calls these functions, like the other layers call theirs; its behaviour is unchanged.
- `binary_cross_entropy` takes its clamp epsilon from `properties::epsilon<T>()`, and `relu` its NaN check from `properties::is_nan` (see Changed above).

### Learn tests
- New `learn_functional` and `nn_new_layers`: values, gradients against finite differences, modes, backend selector, and invalid arguments for the new functions and layers.
- Registered learn tests: `learn_activation`, `learn_text`, `learn_loss`, `optimizer`, `nn_layers`, `nn_trainer`, `nn_conv1d`, `nn_conv_nd`, `learn_functional`, `nn_new_layers`.
- `nn_layers`: `linear` in `batch_first` (shape, values against the formula, one sample, gradients, wrong feature count) and `flatten`.
- `nn_trainer`: `batch_first` batches, a convolution model (`conv2d`, `relu`, `flatten`, `linear`) trained and evaluated through the trainer, `predict` without a batch dimension, a `batch_first` linear model, and a sample of another shape. The column-layout test now passes the class dimension 0 to the loss.
- `nn_conv1d`: `nn::conv1d` against a direct reference for several stride and padding combinations (single sample and batch), gradients with stride and padding, empty batch, and error cases.
- `nn_conv_nd`: shapes, parity with the core ops, gradients, per-dimension options, groups, `conv1d` as `conv_layer<1, T>` with dilation, and errors.
- New `test_learn_loss`: categorical cross-entropy in row and column layouts, per-sample values, and an unknown reduction.
- `learn_functional`: `conv1d`, `conv2d` and `conv3d` against the core ops (plain numbers and options give the same result, per-dimension options, dilation and groups, a single sample, a named backend), gradients of the input, the weight and the bias against finite differences, `no_grad`, and the invalid arguments.
- `learn_functional`: `embedding` with a user-defined fixed-point id type (values, a fractional id, an id out of range).
- `optimizer`: `is_optimizer` accepts a hand-made optimizer that does not derive from `optimizer_base`, rejects one without `zero_grad`, and `built_on_optimizer_base` tells them apart.

#### Known limitations
- The layout is not checked between layers and trainer; a mismatch shows up as a shape error or a wrong result.
- `nn::softmax` and the losses still take the class dimension explicitly (0 for `columns`, -1 for `batch_first`).
- `batch_first` is supported by `linear`, `flatten`, the convolution layers and the trainer. The element-wise layers work in either layout.
- Only zero padding, equal on both sides; no `same` mode, transposed convolution or pooling yet.
- The core convolution backward pass is not differentiable (no higher-order gradients).
- The convolution tests ran on Linux (GCC 13) with OpenBLAS 0.3 and oneDNN 3.1, and in a build without any backend. They have not been run on Windows, macOS or Alpine, nor with MKL. The layout changes (`batch_layout`, `flatten`, the trainer) and the tests that cover them have not been compiled or run yet.
