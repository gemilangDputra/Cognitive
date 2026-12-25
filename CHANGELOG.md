# Changelog

## [Unreleased] - refactor in progress, not a release

Kernel modularization is incomplete. Not ready for release.

### Changed (breaking: include paths; kernel modularization, in progress)
- `core/`, `shape/`, and `detail/` removed; their headers moved to `geometry/`, `tensor/`, and `kernel/native/`.
- BLAS, LAPACK, Eigen, and oneDNN implementations moved to `kernel/`; `backend/` keeps selection and dispatch.
- `cognitive_learn/ops/` and `cognitive_learn/backend/` removed; interfaces are in `functional/`, kernels in `kernel/`.
- Convolution, transposed convolution, pooling, and recurrent ops moved from `include/cognitive/{ops,backend}/` to `include/cognitive_learn/{ops,backend}/`. `<cognitive/tensor/tensor.hpp>` no longer includes convolution; include `<cognitive_learn/ops/conv.hpp>` instead.
- Element functors, native pooling loops, linear algebra batch loops, softmax, unfold/fold, embedding, and positional encoding moved to `kernel/native/`.
- `*_impl` implementation blocks moved to `kernel/impl/`; some option and result types moved to `*_plan.hpp`.
- The oneDNN softmax kernel moved from `backend/onednn.hpp` to `cognitive_learn/backend/softmax_onednn.hpp`.
- `test_conv` renamed `test_learn_conv`; conv and rnn standalone checks moved to `tests_learn/standalone/`.
- Namespaces and names are unchanged.

### Known issues (refactor)
- `ops/arithmetic.hpp`, `functional/rnn.hpp`, and `functional/transformer.hpp` still contain implementation.
- `cognitive_learn/kernel/dispatch/` (convolution and RNN dispatch) does not follow the `backend/` pattern. Not yet decided whether it moves to `cognitive_learn/backend/`.
- `cognitive_learn/activation/` still mixes API and kernel code. Not yet verified which loops remain.
- Naming overlap: `conv`/`convolution`, `pool`/`pooling`, `rnn`/`rnn_layer`.
- `cognitive_vision`, `cognitive_wave`, `tests_vision`, `tests_wave`, `examples`, and `playground` not yet built after this refactor.
- Full test suite with all accelerator backends not yet run.

## [1.0.0] - early release, not yet stable

Early 1.0.0. The API and build options may still change before a stable release.

### Added
- `save` and `load<T>`: tensors to and from `.cten` files and streams (`cognitive/io/` headers `binary`, `codec`, `codec_builtin`, `cten`, `save`, `load`).
  - `cognitive::save(t, "weights")` writes `weights.cten`; `cognitive::load<float>("weights")` reads it. `.cten` is added unless the name already ends with it. Both also take a binary `std::ostream` / `std::istream`.
  - File layout, all little-endian: magic `43 54 45 4E` ("CTEN"), format version, flags, element type name, rank, shape, data size, then elements in row-major order. Views, slices, and column-major tensors save by their logical content.
  - `load<T>` takes an optional memory layout and `autograd::requires_grad`. The result owns its storage. Gradients are not saved.
  - `io::inspect(file)` reads the header only.
  - The element type needs an `io::codec<T>` (`name`, `encode`, `decode`, optional `fixed_size`). `bool`, the integers, `float`, and `double` have one, with exact bits for floating point. `io::writer` and `io::reader` handle little-endian bytes.
  - `load<T>` refuses a mismatched element type name (`std::invalid_argument`). Missing, damaged, cut-short, non-cten, or newer-version files raise `std::runtime_error`.
  - Error codes 1101–1107: cannot open, write failed, bad magic, unsupported version, truncated data, damaged data, element type mismatch.
- `cat` and `stack`, joining tensors along an existing or new dimension.
  - Free functions `cognitive::cat({a, b}, 1)` and `cognitive::stack(parts, 0)` take a braced list, `std::vector`, or `std::span`. Members: `a.cat(b, 1)`, `a.stack({b, c}, 0)`.
  - In-place: `a.cat_(b, 0)`, `a.stack_(b, 0)`. The handle becomes the result; other handles on the old storage are unaffected.
  - The result has its own storage. Inputs may be views, non-contiguous, or column-major.
  - Autograd: each input receives its slice of the output gradient. Inputs that need no gradient receive none.
  - Error codes 119–122: empty list, 0-d input, rank mismatch, shape mismatch.
- In-place `broadcast_to_`, `as_const_`, and `detach_`.
- `autograd::record` overload taking a `std::span` of inputs, so an operation can take a run-time number of inputs. The `std::array` form still works.
- `autograd::needs_graph` for a list of tensors.
- `cholesky`, `qr`, `lu` (`ops/factorizations.hpp`); `eig`, `eigvals`, `eigh`, `eigvalsh`, `schur` (`ops/eigenvalues.hpp`); `trace`, `rank`, `cond` (`ops/matrix_properties.hpp`); `lstsq` (`ops/lstsq.hpp`). Free functions and members, batched, on native, Eigen, and LAPACK backends (`trace` is native only).
  - Gradients for `trace`, `eigvalsh`, `cholesky`, and `lstsq` (`solution`, full rank only).
  - Error codes 427–431: not symmetric, not positive definite, no convergence, empty matrix, rank-deficient `lstsq` gradient.
- `conv1d`, `conv2d`, `conv3d` (`ops/conv.hpp`): convolution with stride, zero padding, dilation, groups, optional bias, and autograd.
  - Shapes: input `{N, C_in, ...}` or `{C_in, ...}`, weight `{C_out, C_in / groups, kernel...}`, bias `{C_out}`. Without a batch dimension the output has none either. Convolution is cross-correlation: the kernel is not flipped.
  - Calls: `conv2d(x, w)`, `conv2d(x, w, bias)`, `conv2d(x, w, opts)`, `conv2d(x, w, bias, opts)`, with `opts` a `conv_options<D>` (`conv1d_options`, `conv2d_options`, `conv3d_options`), e.g. `{.stride = {2, 2}, .padding = {1, 1}, .dilation = {1, 1}, .groups = 1}`.
  - Backend selector: `conv2d<backend::onednn>(x, w, bias)`, as with `matmul`. It applies to the forward pass and both gradients.
    - `native`: direct kernels, parallel over output channels, any type with `+` and `*`.
    - `blas`: im2col plus one `gemm` per sample and group (`float`, `double`).
    - `onednn`: oneDNN forward and backward data/weights (`float`). oneDNN picks its memory format; reorders only when needed; primitives are cached per thread and shape.
    - `eigen`, `lapack`: report an error (no convolution).
    - `automatic` (default): oneDNN for `float`, then BLAS for `float` and `double`, then native. An accelerator is used only if compiled in, enabled, and the problem has at least `backend::onednn_min_conv_work` / `backend::blas_min_conv_work` (2^16) multiply-adds. If oneDNN has no implementation for a call, `automatic` continues with BLAS or native.
  - `enable_onednn(false)` / `enable_blas(false)` steer `automatic` at run time; `backend::last_used()` reports the backend of the last convolution.
  - Autograd: gradients of input, weight, and bias, each only when requested. Gradients are plain tensors; the backward pass is not differentiable.
  - Non-contiguous inputs and weights are accepted and packed once. Empty batches give an empty output.
  - Rough timing on one core, `conv2d` of `{8, 32, 64, 64}` by `{64, 32, 3, 3}`, padding 1, `float`: native 262 ms, BLAS 18 ms, oneDNN 11 ms.
  - Error codes 420–426: wrong input rank, wrong weight shape, invalid `groups`, channel mismatch, stride or dilation below 1, wrong bias shape, padded input smaller than the dilated kernel.
- `transposed_conv{1,2,3}d` (`ops/conv_transpose.hpp`, autograd; native, BLAS, oneDNN) and `pointwise_conv{1,2,3}d`, in `functional::` and `nn::` forms. Error code 1051.
- `max_pool{1,2,3}d` and `avg_pool{1,2,3}d` (`ops/pool.hpp`, autograd) with `native` and `onednn` backends, `ceil_mode`, `dilation` for max pooling; `global_avg_pool`.
- `rnn`, `lstm`, `gru` in `functional::` and `nn::` forms: stacked, bidirectional, dropout between layers, `float` and `double`, weights laid out as in PyTorch.
  - Core op `cognitive::rnn_layer` (`ops/rnn.hpp`, autograd) with `backend/rnn_dispatch.hpp` (`automatic`, `native`, `onednn`) and `backend/rnn_onednn.hpp` (forward and backward).
- `scaled_dot_product_attention` (causal flag, additive mask, dropout), `self_attention`, `cross_attention`, `multi_head_attention` (optional RoPE). The backend selector, including `onednn`, runs the matrix products and softmax.
- `positional_encoding` (sinusoidal) and `rotary_embedding`.
- `transformer_encoder_layer`, `transformer_encoder`, `transformer_decoder_layer`, `transformer_decoder` in `functional::` and `nn::` forms.
- `nn::residual` container, with an optional `nn::shortcut` layer.
- `functional::unfold`, `fold`, `unfold_nd`, `fold_nd`.
- `loss::sparse_categorical_cross_entropy_with_logits` (class indices as targets) and `loss::huber`.
- Gradient clipping on `sgd`, `adam`, `rmsprop`: `set_grad_clip_norm`, `set_grad_clip_value`, `clear_grad_clip`. Applies inside `step()`, leaves stored gradients unchanged, and is not saved in `.copt`. With norm clipping, a step with a NaN or Inf norm is skipped with a warning.
- `weight_decay` (L2) for `sgd` and `rmsprop`; `nesterov` for `sgd`. Written to `.copt` only when on, so older files are byte-identical and still load.
- Error codes 1041–1046 (clipping and weight decay), 1047–1050 (attention, positional encoding, pooling), 1052–1055 (recurrent and transformer ops).
- `properties::numeric_traits<T>` (`properties/numeric_traits.hpp`) with `properties::is_nan(x)` and `properties::epsilon<T>()`.
  - For types with a `std::numeric_limits` specialization they follow it. For other types, `is_nan` asks the type (`!(x == x)`, `false` without `==`), and `epsilon` is measured with `+`, `*`, `/`, `==`.
  - To state the facts directly, specialize `numeric_traits<T>` deriving from `default_numeric_traits<T>` and override only what differs.
- `cognitive_wave` (new optional module, alias `cognitive::wave`, from `include/cognitive_wave/`), enabled by `-DCOGNITIVE_USE_WAVE=ON`. See its README.
  - `wave::signal`: a `tensor<float>` of shape (frames, channels) with sample rate and metadata.
  - Generators: `sine_wave`, `cosine_wave`, `square_wave`, `sawtooth_wave`, `triangle_wave`, `pulse_wave`, `impulse`, `step_signal`, `ramp_signal`, `white_noises`.
  - Operations: `normalize`, `rescale`, `shift`, `reverse`, `pad`, `crop`, `window`, `mix`, as free functions and members, with `_inplace` forms where length is kept.
  - `audio_decoder`, `audio_encoder`, `load_audio`, `save_audio` on libsndfile (WAV, FLAC, Ogg Vorbis, Opus, MP3, AIFF, AU, CAF, as far as libsndfile was built with them).
  - Error codes 1201–1212, warning codes 1251–1253.
  - `tests_wave/`, `examples_wave/`; options `COGNITIVE_BUILD_WAVE_TESTS` / `_EXAMPLES`, `COGNITIVE_HAS_WAVE`, `config::has_wave`.
- Learn (`cognitive_learn`), experimental:
  - `learn::functional`: `embedding`, `dropout`, `layer_norm`, `batch_norm`, `flatten`, plus the activations repeated in the namespace. `functional.hpp` includes them all; each header compiles on its own.
    - `embedding(ids, weight, padding_idx)`: ids of any number-like type; gradient to the weight only; repeated ids add up; padding row gets none.
    - `dropout(x, p, training)`: mask from the library random engine, kept values scaled by `1 / (1 - p)`.
    - `layer_norm(x, normalized_shape, [weight, bias,] eps)` over the last dimensions; `batch_norm(x, running_mean, running_var, [weight, bias,] training, momentum, eps, channel_dim)` with in-place running statistics.
    - `functional::conv1d`, `conv2d`, `conv3d` (`functional/conv.hpp`): plain-function form of the convolution layers. `F::conv2d(x, w)`, `F::conv2d(x, w, bias)`, `F::conv2d(x, w, bias, stride, padding, dilation, groups)`, plus `conv_options<D>` overloads for per-dimension values. The first template argument is the backend selector (`automatic` by default). Same shapes, errors 420–426, and gradients as the core ops; the caller owns weight and bias.
  - New layers on `nn::module`: `nn::embedding`, `nn::dropout`, `nn::layer_norm`, `nn::batch_norm` (`nn/layers/`). `layer_norm` and `batch_norm` take a `batch_layout`.
  - `nn::flatten<T>(start_dim = 1, end_dim = -1)`: merges every dimension after the batch by default (`{N, C, H, W}` -> `{N, C·H·W}`).
  - `nn::conv_layer<D, T, B = backend::automatic>` with `nn::conv1d<T, B>`, `nn::conv2d<T, B>`, `nn::conv3d<T, B>`: `(in, out, kernel, stride = 1, padding = 0, dilation = 1, groups = 1)`, one value per dimension or one per dimension (`{3, 5}`). Weight `{out, in / groups, kernel...}`, bias `{out}`, initialised as other layers (`randn / sqrt(fan_in)`, zero bias). Reports kernel 0, stride 0, and invalid groups at construction; core codes 420–426 at run time. Works in `batch_first`. The old spellings keep working.
  - `nn::batch_layout` (`nn/layout.hpp`): `columns` (samples are columns, `{features, N}`; default and previous behaviour) or `batch_first` (`{N, features...}`).
    - `nn::linear<T>(in, out, layout = columns)`: with `batch_first` computes `x Wᵀ + b` on `{N, in}` (or `{in}`); bias `{out}`; weight `{out, in}` in both layouts.
    - `nn::trainer(model, loss, optimizer, layout = columns)`: with `batch_first`, a sample is `input {features...}` and `target {classes}`; a mini-batch is stacked along a new dimension 0 into `{N, features...}` and `{N, classes}`. `predict` takes one sample without a batch dimension. `trainer::layout()` reports the layout.
  - Training and evaluation modes: `module::train(bool)`, `eval()`, `training()`. `sequential` passes them on. The trainer uses training mode in `fit` / `update` and evaluation mode in `predict` / `evaluate`, and restores the previous mode.
  - `optimizer::is_optimizer` checks behaviour (`value_type`, `config_type`, `add_param`, `step`, `zero_grad`) and no longer requires deriving from `optimizer_base`. The stricter check is `optimizer::built_on_optimizer_base`. `sgd`, `adam`, `rmsprop` satisfy both.
  - `save` and `load` for optimizers (`.copt`), on `optimizer_base`: `opt.save("adam")` writes `adam.copt`; `opt.load("adam")` restores it into an optimizer with the same parameters added in the same order. Both also take a binary stream.
    - Magic `43 4F 50 54` ("COPT"), format version, flags, metadata, data. Metadata: optimizer kind, element type, hyperparameters by name (`learning_rate`, `momentum`, `beta1`, ...), number of parameters. Data: per-parameter state as named `.cten` records: `velocity` (`sgd` with momentum), `m`, `v`, `b1_pow`, `b2_pow` (`adam`), `square_avg` (`rmsprop`). Parameters are not saved.
    - Loading replaces hyperparameters with the file's, and refuses another optimizer kind, element type, parameter count, or mismatched state shape (`std::invalid_argument`). Everything is read and checked before anything changes, so a refused or damaged file leaves the optimizer unchanged.
    - `optimizer::inspect_copt(file)` reads the header only. Header functions and constants are in `optimizer/copt.hpp`.
    - A derived optimizer supports it with `kind`, `visit_config`, `export_state`, and `import_state`.
    - Error codes 1108 (`io_optimizer`, wrong optimizer kind) and 1109 (`io_mismatch`, file does not fit this optimizer).
  - `io_magic` names the expected file kind ("is not a cten file", "is not a copt file"); `io::read_exact`, `read_uint`, `read_string`, `read_magic` are public helpers in `cognitive/io/cten.hpp`.
  - Error codes 1023–1040: `conv_kernel` (1023) and `conv_stride` (1027) are used by the convolution layers; 1024–1026 and 1028 are unused. 1029–1040 cover embedding weight, index and value, dropout probability, normalized shape, norm parameter shape, eps, momentum, batch norm rank, channels and batch size, and layer norm layout.
  - `embedding` (and `nn::embedding::lookup`) accepts ids of any number-like type (not `bool`). A user-defined id is judged by its value through `long double`, with the same errors for non-whole values (1031) and out-of-range indices (1030).
- Build: `build.bat`, the Windows version of `build.sh` with the same options; `.gitattributes` keeps CRLF line endings. `build.bat --help` lists `--sanitizer`.
- Build: `--sanitizer <list>` in `build.sh` and `build.bat`: builds tests and examples with `address`, `thread`, or `undefined` (comma-separated, e.g. `--sanitizer address,undefined`). Each build goes to its own folder (`build/Debug-address+undefined`). `COGNITIVE_SANITIZER` takes the same list; `address,thread` and unknown names are refused at configure time. `BUILD.md` describes this and the Windows runtime DLL requirement.
- Build: new dependency `sndfile` (libsndfile), required only when the wave module is on. Supports `TRY_INSTALL`, `FORCE_INSTALL` (git tag 1.2.2, shared library), and `COGNITIVE_SNDFILE_ROOT`. `build.sh` / `build.bat` accept `--use-dependency wave` and `sndfile`.

### Changed
- NaN handling and epsilon no longer read `std::numeric_limits<T>` directly. A user-defined number without a `numeric_limits` specialization used to get no NaN propagation (`maximum`, `minimum`, `sign`, `relu`, `argmax`/`argmin`, `max`/`min` scans) and epsilon 0 (`svd` tolerances, `binary_cross_entropy` clamp). It now behaves like built-in types. Built-in types behave as before. `binary_cross_entropy` takes its clamp epsilon from `properties::epsilon<T>()`; `relu` takes its NaN check from `properties::is_nan`.
- The comment in `properties/is_number_like.hpp` now states what is true: no concept or `requires` clause asks `std::is_arithmetic` / `std::is_floating_point`; `if constexpr` fast paths for built-in types remain inside functions, each with a generic path.
- Native integer `matmul` reports signed overflow (E0417) instead of undefined behaviour.
- `run_backward`: a node that receives no gradient no longer blocks the gradient of a shared child.
- `nn::conv_layer` now calls the `functional::conv*` functions, like other layers call theirs; behaviour unchanged.
- The project version is `project(cognitive VERSION 1.0.0)` in `CMakeLists.txt` (see `test_version`).

### Fixed
- `tensor/join.hpp` includes the tensor definitions it uses (`access`, `constructors`, `factories`, `views`, `copy`), so it links on its own. `tests/standalone/tensor_join.cpp` now links.
- `parallel_for` rethrows a worker exception on the caller instead of calling `std::terminate`.
- `cognitive_vision`: in-place `store()` locks both images in a fixed order (no deadlock).
- Destroying a very long autograd graph no longer overflows the stack.

### Tests
- `near` renamed `is_near` in tests, because the name collided with `Definition`.
- `test_io`: exact file bytes, round trips of all built-in types (special floating-point values bit for bit, scalars, empty and large tensors), views and layouts, files and streams, a custom codec, wrong element type, every cut-short prefix. Standalone checks `io_save.cpp`, `io_load.cpp`.
- `test_join`: values, layouts, view inputs, errors, gradients (repeated and empty inputs), `no_grad`, in-place forms. Standalone `tensor_join.cpp`.
- `test_conv`: `conv1d`/`conv2d`/`conv3d` against a direct reference (stride, padding, dilation, groups, depthwise, with/without bias, batched/unbatched); every compiled backend against native; gradients against finite differences in 1–3D; `float` gradients of oneDNN and BLAS against native; run-time switches; non-contiguous and shared-storage operands; errors; `no_grad`. Standalone `ops_conv.cpp`.
- `test_numeric_traits`: built-in types against `numeric_limits`; a float wrapper without a specialization (NaN detection, measured epsilon, NaN propagation through `maximum`/`minimum`); a type without `==`; an explicit specialization.
- `test_decomp` and standalone checks for the four new factorization headers.
- `test_learn_conv` (renamed from `test_conv`); conv and rnn standalone checks in `tests_learn/standalone/` (`cognitive_learn_standalone_check`).
- `test_learn_sequence`: rnn, lstm, gru, transformer, residual, unfold/fold. Standalone check for `ops/rnn.hpp`.
- `test_learn_loss`: categorical cross-entropy in row and column layouts, per-sample values, unknown reduction.
- `optimizer_io`: `.copt` round trips and refusals.
- `learn_functional`: `conv1d`/`conv2d`/`conv3d` against core ops (plain numbers and options give the same result; per-dimension option
- `nn_layers`: `linear` in `batch_first` (shape, values, one sample, gradients, wrong feature count), and `flatten`.
- `nn_trainer`: `batch_first` batches, a conv model (`conv2d`, `relu`, `flatten`, `linear`) trained and evaluated through the trainer, `predict` without a batch dimension, a `batch_first` linear model, a sample of another shape. The column-layout test passes class dimension 0 to the loss.
- `nn_conv1d`: `nn::conv1d` against a direct reference for several stride and padding combinations, gradients, empty batch, errors.
- `nn_conv_nd`: shapes, parity with core ops, gradients, per-dimension options, groups, `conv1d` as `conv_layer<1, T>` with dilation, errors.
- `optimizer`: `is_optimizer` accepts a hand-made optimizer not deriving from `optimizer_base`, rejects one without `zero_grad`; `built_on_optimizer_base` tells them apart.

### Known limitations
- The layout is not checked between layers and trainer; a mismatch shows up as a shape error or a wrong result.
- `nn::softmax` and the losses still take the class dimension explicitly (0 for `columns`, -1 for `batch_first`).
- `batch_first` is supported by `linear`, `flatten`, the convolution layers, and the trainer. Element-wise layers work in either layout.
- Only zero padding, equal on both sides; no `same` mode, transposed convolution, or pooling in the layers yet.
- The core convolution backward pass is not differentiable (no higher-order gradients).
- Convolution tests ran on Linux (GCC 13) with OpenBLAS 0.3 and oneDNN 3.1, and in a build without any backend. Not run on Windows, macOS, Alpine, or with MKL. The layout changes (`batch_layout`, `flatten`, trainer) and their tests have not been compiled or run yet.