# Autograd for OpenCL vision operations: design proposal

Status: **proposal, not implemented.**

## Where the graph lives

`cl_image` stays a value type without gradients, like `vision::image`. The differentiable forms are functions on device tensors, in their own namespace:

```cpp
namespace v = cognitive::vision;
using T = cognitive::tensor<float, cognitive::device::kind::opencl>;   // (h, w, c) or (n, h, w, c)

T y = v::diff::gaussian_blur(x, 5, 1.2);
y.sum().backward();                                                    // x.grad() is filled
```

This keeps the in-place forms of `cl_image` away from the graph, and lets `nn` layers use the operations without converting types. Each function computes its values with the existing `cl_image` kernels and records one node with `autograd::record`, saving the inputs the backward pass reads so that their versions are checked.

## Operations

| Operation | Backward | Saved | Effort |
|---|---|---|---|
| `invert`, `adjust_brightness_contrast`, `gray_to_rgb`, `to_grayscale`, `apply_mask` | tensor expressions | mask | small |
| `clamp_pixels` | mask of the samples inside the range, with the tie rule of tensor `clamp` | input | small |
| `crop`, `pad`, `flip_*`, `rotate90` | the inverse index map; for replicate and reflect borders `pad` adds the copies back | nothing | small |
| `filter_2d`, `filter_separable`, box, Gaussian, Sobel, Scharr, Laplacian | adjoint correlation into a `(h + kh - 1, w + kw - 1)` buffer, then the adjoint of `pad` | nothing | medium |
| `resize`, `scale`, `translate`, `rotate`, warps | scatter of the interpolation weights | the matrix | medium to large |
| `erode`, `dilate`, `median_blur` | route the gradient to the selected sample | input | medium |
| `rgb_to_hsv`, `hsv_to_rgb`, `gradient_magnitude`, `bilateral_filter` | analytic; in `bilateral_filter` the weights depend on the input too | input | medium to large |
| `threshold`, `in_range`, `segment_hsv`, `canny`, corners, Hough, k-means, Otsu | none: not offered in `diff` | | |

## Points to decide first

1. **CPU parity.** The project compares device and CPU results, but the CPU vision operations are not designed or tested for gradients today. Proposal: write `vision::diff` for both devices and test them against each other and against finite differences.
2. **Ties** in `clamp`, `erode`, `dilate` and `median`: follow the tensor rules (`min` / `max` / `clamp`), so that a pipeline written with tensors gives the same gradient.
3. **Scatter on the device.** OpenCL 1.2 has no atomic float add. Either loop over input pixels and gather from the few outputs that can reach each (fixed bound for resize, not for a general warp), or use `atomic_cmpxchg` loops, whose summation order, and so the last bits, can change from run to run. Proposal: gather for resize, and leave warps out of the first version.
4. **Kernel gradients** (learning the weights of `filter_2d`): out of scope; `nn::conv2d` does this.

## Order of work

1. Point-wise and index operations, with the test harness (finite differences and CPU against device).
2. Linear filters and the adjoint of `pad`.
3. Resize, then morphology and median.
4. Colour conversions, bilateral, and warps if they are needed.
