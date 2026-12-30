# OpenCL

Enable with `-DCOGNITIVE_USE_OPENCL=ON`. Support is experimental.

```cpp
#include <cognitive/tensor/tensor_opencl.hpp>
using gpu_tensor = cognitive::tensor<float, cognitive::device::kind::opencl>;

gpu_tensor a({1.f, 2.f, 3.f});
auto b = (a * 2.f).exp();   // queued
std::cout << b;             // waits and copies to the host
```

## Differences from CPU tensors

- Element types: integers (not `bool`), `float`, `double` (`double` needs `cl_khr_fp64`).
- At most 8 dimensions.
- Operations are asynchronous on an in-order queue. Reading values or `wait()` blocks.
- Comparisons and logic return `tensor<std::uint8_t>` (`mask_type`). Count with `mask.astype<std::int64_t>().sum()`; a `uint8` sum wraps at 255.
- Overflow and division by zero are not checked; integer sums wrap.
- `mean` is for floating point only.
- `astype<U>()` converts element types. It refuses a tensor that requires grad while grad mode is on.
- `from_host(cpu_tensor)` and `to_host()` move data.
- Autograd works for `float` and `double`.
- Element-by-element writes are slow.

## Supported operations

Factories, views, element-wise math, reductions, comparisons, `argmax`/`argmin`, norms, `cat`/`stack`, `diag`, `matmul`/`dot`, and linear algebra. `eig` and `eigvals` return host tensors.

## Device layer

Namespace `cognitive::device::opencl`:

| Item | Purpose |
| --- | --- |
| `devices()`, `select(device_type)` | List or pick devices (`any`, `gpu`, `cpu`) |
| `context::create(...)`, `default_context()` | Device context and queue |
| `buffer<T>` | Device memory: `write`, `read`, `fill` |
| `task` | One kernel: `run(items, args...)` |

```cpp
#include <cognitive/device/opencl/opencl.hpp>
namespace cl = cognitive::device::opencl;

auto ctx = cl::context::create(cl::device_type::any);
cl::buffer<float> a(ctx, std::vector<float>{1, 2}), b(ctx, std::vector<float>{3, 4}), out(ctx, 2);
cl::task add(ctx, "basic.cl", "add", "-DT=float");
add.run(2, a, b, out);
auto result = out.read();
```

## Environment variables

- `COGNITIVE_OPENCL_KERNEL_DIR`: override the kernel directory.
- `COGNITIVE_OPENCL_MATMUL=tiled`: force tiled matmul.
