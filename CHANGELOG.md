# Changelog

## [Unreleased]

### Added

- OpenCL tensor: `argmax`, `argmin`, `norm`, `length`, `distance`, `cat`, `stack` (also `cat_`, `stack_`), `diag`, `pow_`, `<<`, `== != < > <= >=`, `&& || !`, `& | ^`, `all`, `any` and `astype<U>()` (from integers). Comparisons and logic return `tensor<std::uint8_t>` with 1 / 0.
- OpenCL tensor: `maximum`, `minimum` and `pow` take a number as well as a tensor.

- `tensor<T, device::kind::opencl>` (`cognitive/tensor/tensor_opencl.hpp`), `device/opencl/runtime.hpp` (default context, kernel cache) and log code 1307.

- `tensor::device()` and `tensor::to(device::kind)`. Only `cpu` works; other devices raise `device_unsupported` (1306).

- Experimental OpenCL layer (`COGNITIVE_USE_OPENCL`): `device::opencl` platform list, `context`, `buffer<T>`, `task`. Log codes 1301-1305.

- `cognitive/device/kind.hpp`: `device::kind` (`cpu`, `opencl`, `cuda`). Only `cpu` is implemented.

### Changed

- **Breaking:** `cognitive/memory/` moved to `cognitive/device/cpu/`, and namespace `cognitive::memory` is now `cognitive::device::cpu`.

## [1.1.0] - 2026-12-26

### Added

- Losses: `loss::l1`, `loss::nll`, `loss::kl_divergence`, `loss::kl_divergence_with_logits`, `loss::cosine_embedding`, `loss::contrastive`.
- `cognitive_learn/data/` (namespace `cognitive::learn::data`): `sample`, `mini_batch`, `batch_layout`, `make_batch`.
- Log codes `loss_target_value` (1056) and `batch_range` (1057).

### Changed

- `sample`, `mini_batch` and `batch_layout` moved to `data`. The `nn::` names still work.
