# Get Started

## The library in one paragraph

You create `cognitive::tensor` objects, compute with them, and ask autograd for gradients when you need them. The Learn, Vision and Wave modules build on the same tensor.

## First program

```cpp
#include <cognitive/cognitive.hpp>
#include <iostream>

int main() {
    using cognitive::tensor;

    tensor<float> a({{1.f, 2.f}, {3.f, 4.f}});
    auto b = tensor<float>::ones({2, 2});

    std::cout << a + b << '\n';
    std::cout << a.matmul(b) << '\n';
    std::cout << a.sum() << '\n';
}
```

Link it with `cognitive::cognitive` (see [Installation](INSTALL.md#verify-the-installation)).

## General workflow

1. **Create** data with a [factory](cognitive/factory.md), a nested list, or a [file](cognitive/io.md).
2. **Transform** it with [element-wise](cognitive/eltwise.md), [shape](cognitive/shape.md), [reduction](cognitive/reduction.md) and [linear algebra](cognitive/linalg.md) operations.
3. **Differentiate** with [autograd](cognitive/autograd.md).
4. **Save** results as `.cten` files.

## Next steps

- [Core module](cognitive/index.md)
- [Train a neural network](learn/nn/trainer.md)
- [Process images](vision/index.md)
- [Work with audio](wave/index.md)
