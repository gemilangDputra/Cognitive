# Cognitive Core

The foundation of the library: the tensor, its operations, and the infrastructure behind them. Include `<cognitive/cognitive.hpp>` for the tensor and its main operations.

## Documentation

### Fundamentals

- [Get started](get-started.md)
- [Tensor](tensor.md)
- [Factories and initialization](factory.md)
- [Shape and views](shape.md)

### Operations

- [Element-wise](eltwise.md)
- [Reductions](reduction.md)
- [Linear algebra](linalg.md)

### Infrastructure

- [Autograd](autograd.md)
- [Memory and threading](memory.md)
- [Devices](device.md)
- [Backends](backend.md)
- [OpenCL](opencl.md)
- [Input and output](io.md)

## How the pieces fit

A tensor is a handle holding geometry (shape, stride, offset) and a shared reference to [storage](memory.md). Its [device](device.md) is part of its type. For CPU tensors, a [backend](backend.md) chooses the kernel that runs an operation. When an input requires a gradient, [autograd](autograd.md) records the operation.
