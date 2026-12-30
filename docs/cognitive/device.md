# Device Management

The device is part of the tensor type and fixed at compile time.

```cpp
enum class cognitive::device::kind { cpu, opencl, cuda };
```

`cpu` and `opencl` have tensor implementations. `cuda` is only an enumerator; there is no CUDA support.

## Moving tensors

```cpp
template<cognitive::device::kind D> cognitive::tensor<T, D> to() const;
```

`to<D>()` for the current device returns the same handle; otherwise it copies. There is no runtime form `to(kind)`. Include `<cognitive/tensor/tensor_opencl.hpp>` for OpenCL.

```cpp
constexpr auto gpu = cognitive::device::kind::opencl;
auto g = x.to<gpu>();
auto h = g.to<cognitive::device::kind::cpu>();   // waits, then copies back
```

A tensor that requires grad cannot be moved while grad mode is on; use `x.detach().to<gpu>()`. Operands on different devices are a compile error.

## See also

[OpenCL](opencl.md), [Backends](backend.md)
