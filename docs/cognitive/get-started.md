# Core: Get Started

```cpp
#include <cognitive/cognitive.hpp>
#include <iostream>

int main() {
    using cognitive::tensor;
    namespace autograd = cognitive::autograd;

    auto x = tensor<double>::full({3}, 2.0, autograd::requires_grad);
    auto loss = (x * x).sum();
    loss.backward();

    std::cout << *x.grad() << '\n';   // tensor([4., 4., 4.])
}
```

## Key rules

- Copying a tensor shares its data. Use `copy()` for an independent one.
- Shapes are `cognitive::shape_t` (`std::vector<std::size_t>`). Negative dimension indices count from the end.
- There is no implicit type conversion between tensors.
- Errors are C++ exceptions with a library error code in the message. See [Errors](errors.md).

Next: [Tensor](tensor.md), then [Autograd](autograd.md).
