# Changelog

## [1.2.0] - 2026-12-27

### Added

- Learn: every `nn` layer, `sequential`, `residual` and `trainer` work on OpenCL. Layers take the device as their last template argument (`nn::linear<float, device::kind::opencl>`, `nn::conv2d<float, backend::automatic, device::kind::opencl>`); containers and the trainer take it from the layers. Initial weights are made on the host, so a seed gives the same weights on both devices. Samples stay on the host and the trainer moves each batch.
- Learn: `data::mini_batch<T, D>`, `data::to_device<D>(batch)`, `nn::device_of_v<M>`, `nn::stateless_module`; `num_parameters()` on every layer.
- Learn: `relu`, `gelu`, `sigmoid`, `tanh`, `softmax`, `dropout`, `flatten`, `embedding`, `layer_norm`, `batch_norm`, positional encodings, attention and the transformer functionals work on OpenCL tensors. The OpenCL `dropout` mask differs from the CPU one for the same seed.
- OpenCL tensor: `erf`, `cl_buffer`, `empty_on`, `from_flat_on`, `packed`.
- Learn: `conv1d/2d/3d`, `transposed_conv*`, `pointwise_conv*`, pooling, `unfold` / `fold`, `rnn_layer`, `rnn`, `lstm` and `gru` work on OpenCL tensors (`backend::automatic` only). Their kernels are in `cognitive_learn/kernel/opencl/program/`, found through `COGNITIVE_LEARN_OPENCL_KERNEL_DIR`. The device RNN is made of tensor operations. The `take_rows` / `add_rows` kernels live there too and are not tensor members.
- Learn: every loss function works on OpenCL tensors; the device is deduced from the arguments. Index targets, target checks and norm clipping stay on the device. Value checks there are on without `NDEBUG` and off with it (`COGNITIVE_LEARN_DEVICE_CHECKS`): off, a bad target gives NaN and a non-finite gradient norm is not caught.
- Learn: `sgd`, `adam` and `rmsprop` take a device (`sgd<float, device::kind::opencl>`, default CPU). `.copt` files move between devices.
- OpenCL tensor: `t(i, j) = v` writes one element (queued).
- `to<device::kind::cpu>()` and `to<device::kind::opencl>()` on both tensors. A tensor that requires grad is refused in grad mode.

### Changed

- Learn: the transposed, pointwise and pooling layer names (`transposed_conv2d`, `max_pool2d`, ...) are now aliases of one class template per family. Code that specialized or forward-declared them must change.
- OpenCL kernel paths are recognised as absolute on Windows too.
- OpenCL `matmul` uses a tiled kernel with local work-groups on GPUs and accelerators (`COGNITIVE_OPENCL_MATMUL=tiled` forces it).
- OpenCL reductions scale with the device (256 to 16384 parts, combined in levels); long lanes of `sum` / `mean` / `max` / `min` / `argmax` / `argmin` along a dimension are split.
- OpenCL operations with a number pass it to the kernel; no buffer is made for it.
- OpenCL element-wise kernels skip the index arithmetic for packed data.
- OpenCL `rand`, `randn`, `randint`, `arange`, `eye` and floating `linspace` are computed on the device. The random numbers for a seed differ from earlier builds and from the CPU tensor.

## [1.1.0] - 2026-12-26

### Added

- OpenCL tensor: `argmax`, `argmin`, `norm`, `length`, `distance`, `cat`, `stack` (also `cat_`, `stack_`), `diag`, `pow_`, `<<`, `== != < > <= >=`, `&& || !`, `& | ^`, `all`, `any` and `astype<U>()` (from integers). Comparisons and logic return `tensor<std::uint8_t>` with 1 / 0.
- OpenCL tensor: `maximum`, `minimum` and `pow` take a number as well as a tensor.
- OpenCL tensor: the remaining factories (`randint`, `rand` / `randn` with bounds, `eye` with a layout, `requires_grad` forms) and in-place operations (`transpose_` and the other views, `maximum_`, `minimum_`, `clamp_`, `clamp_min_`, `clamp_max_`).
- OpenCL tensor: member `cat`, `stack`, `cat_`, `stack_` for many tensors.
- `astype<U>()` converts from float and double too (to integers: toward zero, saturating, NaN gives 0).
- `build.sh` / `build.bat`: `--use-dependency opencl`.

- `tensor<T, device::kind::opencl>` (`cognitive/tensor/tensor_opencl.hpp`), `device/opencl/runtime.hpp` (default context, kernel cache) and log code 1307.

- `tensor::device()` and `tensor::to(device::kind)`. Only `cpu` works; other devices raise `device_unsupported` (1306).

- Experimental OpenCL layer (`COGNITIVE_USE_OPENCL`): `device::opencl` platform list, `context`, `buffer<T>`, `task`. Log codes 1301-1305.

- `cognitive/device/kind.hpp`: `device::kind` (`cpu`, `opencl`, `cuda`). Only `cpu` is implemented.

- Losses: `loss::l1`, `loss::nll`, `loss::kl_divergence`, `loss::kl_divergence_with_logits`, `loss::cosine_embedding`, `loss::contrastive`.
- `cognitive_learn/data/` (namespace `cognitive::learn::data`): `sample`, `mini_batch`, `batch_layout`, `make_batch`.
- Log codes `loss_target_value` (1056) and `batch_range` (1057).

### Changed

- **Breaking:** `cognitive/memory/` moved to `cognitive/device/cpu/`, and namespace `cognitive::memory` is now `cognitive::device::cpu`.
- `sample`, `mini_batch` and `batch_layout` moved to `data`. The `nn::` names still work.