## [Released] v0.9.5

### Added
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

### Tests
- New `test_join`: values, layouts, view inputs, errors, gradients (including repeated and empty inputs), `no_grad`, and in-place forms.
- New standalone check `tests/standalone/tensor_join.cpp`.
- New `test_conv`: `conv1d`, `conv2d` and `conv3d` against a direct reference (stride, padding, dilation, groups, depthwise, with and without bias, batched and not), every compiled-in backend against native, gradients against finite differences in all three dimensionalities, `float` gradients of oneDNN and BLAS against native, run-time switches, non-contiguous and shared-storage operands, errors, `no_grad`.
- New standalone check `tests/standalone/ops_conv.cpp`.

### Learn (experimental)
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

### Learn tests
- Registered learn tests: `learn_activation`, `learn_text`, `learn_loss`, `optimizer`, `nn_layers`, `nn_trainer`, `nn_conv1d`, `nn_conv_nd`.
- `nn_layers`: `linear` in `batch_first` (shape, values against the formula, one sample, gradients, wrong feature count) and `flatten`.
- `nn_trainer`: `batch_first` batches, a convolution model (`conv2d`, `relu`, `flatten`, `linear`) trained and evaluated through the trainer, `predict` without a batch dimension, a `batch_first` linear model, and a sample of another shape. The column-layout test now passes the class dimension 0 to the loss.
- `nn_conv1d`: `nn::conv1d` against a direct reference for several stride and padding combinations (single sample and batch), gradients with stride and padding, empty batch, and error cases.
- `nn_conv_nd`: shapes, parity with the core ops, gradients, per-dimension options, groups, `conv1d` as `conv_layer<1, T>` with dilation, and errors.
- New `test_learn_loss`: categorical cross-entropy in row and column layouts, per-sample values, and an unknown reduction.

#### Known limitations
- The layout is not checked between layers and trainer; a mismatch shows up as a shape error or a wrong result.
- `nn::softmax` and the losses still take the class dimension explicitly (0 for `columns`, -1 for `batch_first`).
- `batch_first` is supported by `linear`, `flatten`, the convolution layers and the trainer. The element-wise layers work in either layout.
- Only zero padding, equal on both sides; no `same` mode, transposed convolution or pooling yet.
- The core convolution backward pass is not differentiable (no higher-order gradients).
- The convolution tests ran on Linux (GCC 13) with OpenBLAS 0.3 and oneDNN 3.1, and in a build without any backend. They have not been run on Windows, macOS, nor with MKL. The layout changes (`batch_layout`, `flatten`, the trainer) and the tests that cover them have not been compiled or run yet.
