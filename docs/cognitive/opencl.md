# OpenCL layer (experimental)

`-DCOGNITIVE_USE_OPENCL=ON`, then `#include <cognitive/device/opencl/opencl.hpp>`. The tensor is `tensor<T, device::kind::opencl>` (below); `context`, `buffer` and `task` are the layer under it.

## Tensor

```cpp
#include <cognitive/tensor/tensor_opencl.hpp>

cognitive::tensor<float, cognitive::device::kind::opencl> x({{1.f, -2.f}, {3.f, 4.f}});

std::cout << x;                          // waits, copies to the host, prints like a CPU tensor
x.pow(2.f); cognitive::maximum(x, 0.f);  // numbers work where tensors do
x.argmax(1); x.argmin();                 // tensor<std::int64_t>
x.norm(); x.distance(x, 1.0);            // also length(); with a dim and keepdim
cognitive::cat({x, x}, 1); x.stack(x, 0);
cognitive::diag(x);                      // 1-d -> matrix, 2-d -> diagonal

auto m = x > 0.f && x < 4.f;             // tensor<std::uint8_t>: 1 = true, 0 = false
m.any(); x.all();                        // bool (waits)
m.astype<float>() * x;                   // use a mask as numbers
m.astype<std::int64_t>().sum();          // count (a uint8 sum wraps at 255)
```

## Linear algebra

The linear algebra of the CPU tensor works with `float` and `double`. `eig`, `eigvals` and `schur` are hybrid: the Hessenberg reduction runs on the device, the QR iteration on the host, so the speed-up is limited. `schur` returns OpenCL tensors; `eig` and `eigvals` return host tensors (OpenCL C has no complex type).

## Device layer

```cpp
namespace cl = cognitive::device::opencl;

auto ctx = cl::context::create(cl::device_type::any);       // GPU first
cl::buffer<float> a(ctx, std::vector<float>{1, 2}), b(ctx, std::vector<float>{3, 4}), out(ctx, 2);
cl::task add(ctx, "basic.cl", "add", "-DT=float");
add.run(2, a, b, out);                                      // queued
std::vector<float> result = out.read();                     // waits
```

- `.cl` files are read at run time from `include/cognitive/kernel/opencl/program/`; `COGNITIVE_OPENCL_KERNEL_DIR` in the environment overrides the directory.
- One context has one in-order queue, so tasks run in the order given. There is no global instance.
- The caller makes sure the buffers are large enough for the work-item count.

## Moving data and writing elements

```cpp
auto g = x.to<cognitive::device::kind::opencl>();   // copy to the device
g(0, 1) = 5.f;                                      // queued write of one element
auto h = g.to<cognitive::device::kind::cpu>();      // waits, then copies back
```

A gradient does not cross devices: use `detach().to<D>()`. Writing many elements one by one is slow; build them on the CPU and copy once.

## Performance notes

- `matmul` is tiled on GPUs and accelerators. CPU devices use the simple kernel; `COGNITIVE_OPENCL_MATMUL=tiled` forces the tiled one.
- Random numbers come from Philox 4x32-10 on the device. `cognitive::random::seed` makes them reproducible; they differ from the CPU tensor's.
