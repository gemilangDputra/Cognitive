# Changelog

## [1.5.0] - 2026-12-29

### Added in 1.5.0

- Learn: `cosine_similarity` with opencl kernel.
- Learn: `softplus` activation (`activation::softplus`, `softplus_`, `functional::softplus`, `nn::softplus`), with oneDNN, Eigen and OpenCL kernels.
- Learn: `elastic_net_regressor`, `svr_regressor` (linear, RBF and polynomial kernels), `gradient_boosting_regressor` and `extra_trees_regressor`.
- Learn: `logistic_regression`, `knn_classifier`, `gaussian_nb_classifier`, `gradient_boosting_classifier` and `extra_trees_classifier`.
- Learn: `tree_splitter::random` in the decision tree options, and `knn_options::n_jobs`.
- Learn: `svc_classifier` (linear, RBF and polynomial kernels; one against the rest for more than two classes).
- Learn: `focal`, `hinge` and `log_cosh` losses.
- Error codes `E1067` and `E1068`.
- Tests `learn_ensembles`, `learn_classifiers` and `learn_elastic_net_svr`.

### Changed in 1.5.0

- All tree models share one tree implementation (`common/cart.hpp`), and it reuses its buffers between nodes. Forests, classifiers and linear models share their common code. `lasso_regressor` is now the elastic net with `l1_ratio = 1`.
- `knn_regressor` predicts large inputs on several threads.
- Activations on OpenCL tensors run in one kernel pass for `sigmoid`, `softplus` and `gelu`, and for the backward of `relu`, `sigmoid`, `tanh`, `softplus` and `gelu`.
- The backward of `softplus` uses the oneDNN / Eigen sigmoid kernels, and the backward of `gelu` no longer computes `float` and `double` through `long double`.
- `svr_regressor` and `svc_classifier` share one SMO solver (`common/smo.hpp`); `svr_kernel` is now an alias of `svm_kernel`.
- OpenCL convolution, pooling and recurrent operations ignore the backend argument, like the other OpenCL operations.

## [1.4.0] - 2026-12-28

### Added in 1.4.0

- Learn: regression models in `cognitive_learn/regression/`, all with `fit` and `predict`:
  - `linear_regressor`: closed form or gradient descent, with an optional intercept and a loss history.
  - `ridge_regressor` (L2 penalty) and `lasso_regressor` (L1 penalty, coordinate descent).
  - `knn_regressor`: brute-force search with uniform or distance weights.
  - `decision_tree_regressor` and `random_forest_regressor` (bootstrap samples, parallel training through `n_jobs`).
- Learn: classifiers in `cognitive_learn/classification/`: `decision_tree_classifier` (Gini or entropy) and `random_forest_classifier`, both with `predict` and `predict_proba`.
- Error codes `E1058`-`E1064` and `E1066`, and warning `W1065` for a lasso fit that does not converge.
- Tests `learn_linear_regression`, `learn_tree_regression`, `learn_more_regression` and `learn_tree_classification`.

### Fixed in 1.4.0

- OpenCL: renamed a variable called `near` to `nearest` in `opencl_ops.hpp`. It clashed with the `near` macro of the Windows headers and stopped the build.

### Notes

- Linear and ridge regression compute on the device of their tensors. Lasso, KNN and the tree models work on the host and copy OpenCL tensors there and back.

## [1.3.0] - 2026-12-27

### Added in 1.3.0

- OpenCL tensor: linear algebra with `float` and `double`, as members and as `cognitive::` functions: `solve`, `inv`, `det`, `trace`, `rank`, `cond`, `cholesky`, `qr`, `lu`, `svd`, `eigh`, `eigvalsh`, `lstsq` (`cognitive/tensor/opencl_linalg.hpp`, included by `tensor_opencl.hpp`). Shapes, batches, errors and gradients are those of the CPU tensor.
- OpenCL tensor: `eig`, `eigvals` and `schur` (`float`, `double`). Hybrid: Hessenberg reduction on the device, QR iteration on the host.
- OpenCL kernels `linalg.cl`: LU with partial pivoting, back substitution, Cholesky, Householder QR, and parallel Jacobi iterations (one-sided for `svd`, two-sided for `eigh`).
- Vision: `vision::cl_image` and OpenCL versions of colour and intensity operations, linear, median and bilateral filters, Sobel / Scharr / Laplacian, morphology, threshold, resize, scale and warps (`cognitive_vision/opencl/`, kernels in `opencl/program/vision.cl`).
- Vision: `cl_image` versions of `pad`, `crop`, `flip_*`, `rotate`, `rotate90`, `translate`, `in_range`, `segment_hsv`, `apply_mask`, `gradient_direction`, `canny`, Harris / Shi-Tomasi, the Hough transforms and `kmeans_segment`.
- Vision: member functions on `cl_image` matching `vision::image`, with `clone()` and the in-place forms.
- Vision: `vision::cl_image_batch`, `vision::cl_frame_uploader`, `upload_frame` and `download_frame` (`cognitive_vision/opencl/batch.hpp`).
- Vision: benchmark `cognitive_vision_benchmark_opencl` and `examples_vision/benchmark_opencl.sh`.
- Tests `opencl_linalg` (OpenCL results and gradients against the CPU ones, `eig` / `schur` included) and `vision_opencl`, including large pictures (`COGNITIVE_VISION_TEST_SIZE=WxH`).

### Changed in 1.3.0

- The result structs `svd_result`, `qr_result`, `lu_result`, `eigh_result`, `lstsq_result` and `schur_result` have a second template argument, the device (default `cpu`). Code that forward-declared them must change.
- The linear algebra functions deduce the device of their arguments. Code that passed all their template arguments explicitly, or took their address, may need to change.
- The shape rules and gradients of the linear algebra operations are written once for both devices.
- Vision OpenCL: `median_blur` accepts any odd `ksize` (the limit of 15 is gone); large filters use local-memory tiles on non-CPU devices; `otsu_threshold` counts its histogram on the device.

### Fixed

- Vision: an installed or moved package finds `vision.cl` under its own prefix (also with `cmake --install --prefix`); the path was fixed at configure time.

### Not on OpenCL

- `eig` and `eigvals` return host tensors, as OpenCL C has no complex type.
- A backend (`solve<backend::lapack>`) is accepted and ignored, as for `matmul`.

## [1.2.0] - 2026-12-27

### Added in 1.2.0

- Learn: every `nn` layer, `sequential`, `residual` and `trainer` work on OpenCL. Layers take the device as their last template argument (`nn::linear<float, device::kind::opencl>`, `nn::conv2d<float, backend::automatic, device::kind::opencl>`); containers and the trainer take it from the layers. Initial weights are made on the host, so a seed gives the same weights on both devices. Samples stay on the host and the trainer moves each batch.
- Learn: `data::mini_batch<T, D>`, `data::to_device<D>(batch)`, `nn::device_of_v<M>`, `nn::stateless_module`; `num_parameters()` on every layer.
- Learn: `relu`, `gelu`, `sigmoid`, `tanh`, `softmax`, `dropout`, `flatten`, `embedding`, `layer_norm`, `batch_norm`, positional encodings, attention and the transformer functionals work on OpenCL tensors. The OpenCL `dropout` mask differs from the CPU one for the same seed.
- OpenCL tensor: `erf`, `cl_buffer`, `empty_on`, `from_flat_on`, `packed`.
- Learn: `conv1d/2d/3d`, `transposed_conv*`, `pointwise_conv*`, pooling, `unfold` / `fold`, `rnn_layer`, `rnn`, `lstm` and `gru` work on OpenCL tensors (`backend::automatic` only). Their kernels are in `cognitive_learn/kernel/opencl/program/`, found through `COGNITIVE_LEARN_OPENCL_KERNEL_DIR`. The device RNN is made of tensor operations. The `take_rows` / `add_rows` kernels live there too and are not tensor members.
- Learn: every loss function works on OpenCL tensors; the device is deduced from the arguments. Index targets, target checks and norm clipping stay on the device. Value checks there are on without `NDEBUG` and off with it (`COGNITIVE_LEARN_DEVICE_CHECKS`): off, a bad target gives NaN and a non-finite gradient norm is not caught.
- Learn: `sgd`, `adam` and `rmsprop` take a device (`sgd<float, device::kind::opencl>`, default CPU). `.copt` files move between devices.
- OpenCL tensor: `t(i, j) = v` writes one element (queued).
- `to<device::kind::cpu>()` and `to<device::kind::opencl>()` on both tensors. A tensor that requires grad is refused in grad mode.

### Changed in 1.2.0

- Learn: the transposed, pointwise and pooling layer names (`transposed_conv2d`, `max_pool2d`, ...) are now aliases of one class template per family. Code that specialized or forward-declared them must change.
- OpenCL kernel paths are recognised as absolute on Windows too.
- OpenCL `matmul` uses a tiled kernel with local work-groups on GPUs and accelerators (`COGNITIVE_OPENCL_MATMUL=tiled` forces it).
- OpenCL reductions scale with the device (256 to 16384 parts, combined in levels); long lanes of `sum` / `mean` / `max` / `min` / `argmax` / `argmin` along a dimension are split.
- OpenCL operations with a number pass it to the kernel; no buffer is made for it.
- OpenCL element-wise kernels skip the index arithmetic for packed data.
- OpenCL `rand`, `randn`, `randint`, `arange`, `eye` and floating `linspace` are computed on the device. The random numbers for a seed differ from earlier builds and from the CPU tensor.

## [1.1.0] - 2026-12-26

### Added in 1.1.0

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
