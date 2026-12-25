# Get Started with the Core Library

Find the line that fits a set of points, using tensors and autograd only.

## Requirements

A C++20 compiler, CMake 3.18 or newer, and spdlog.

## 1. Set up

Put your program next to a copy of Cognitive:

```text
my_app/
  CMakeLists.txt
  main.cpp
  cognitive/        the Cognitive repository
```

`CMakeLists.txt`:

```cmake
cmake_minimum_required(VERSION 3.18)
project(fit_line CXX)

add_subdirectory(cognitive)

add_executable(fit_line main.cpp)
target_link_libraries(fit_line PRIVATE cognitive::cognitive)
```

If Cognitive is already [installed](../INSTALL.md), replace `add_subdirectory(cognitive)` with `find_package(cognitive 1.0 CONFIG REQUIRED)`.

## 2. Write the program

`main.cpp`:

```cpp
#include <cognitive/cognitive.hpp>

#include <cstdio>
#include <vector>

int main() {
    using cognitive::tensor;
    namespace autograd = cognitive::autograd;

    // Points on the line y = 2x + 1.
    std::vector<float> xs, ys;
    for (int i = -10; i <= 10; ++i) {
        xs.push_back(i / 10.0f);
        ys.push_back(2.0f * (i / 10.0f) + 1.0f);
    }
    auto x = tensor<float>::from_flat({xs.size(), 1}, xs);
    auto y = tensor<float>::from_flat({ys.size(), 1}, ys);

    auto w = tensor<float>::zeros({1, 1});   // slope
    auto b = tensor<float>::zeros({1, 1});   // intercept
    w.set_requires_grad(true);
    b.set_requires_grad(true);

    for (int step = 0; step < 200; ++step) {
        w.zero_grad();
        b.zero_grad();

        auto error = x.matmul(w) + b - y;
        auto loss = (error * error).sum() * (1.0f / static_cast<float>(xs.size()));
        loss.backward();

        autograd::no_grad_guard guard;   // the update itself is not recorded
        w -= *w.grad() * 0.2f;
        b -= *b.grad() * 0.2f;
    }

    std::printf("w = %.3f, b = %.3f\n", w.item(), b.item());
}
```

## 3. Build and run

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/fit_line
```

Output:

```text
w = 2.000, b = 1.000
```

## How it works

1. `x` and `y` hold points on `y = 2x + 1`.
2. `w` and `b` start at zero and track gradients.
3. `backward()` fills the gradients of the mean squared error.
4. The update runs inside `no_grad_guard`, so it is not recorded. `zero_grad` clears the gradients before the next step.

## Next

- [Cognitive Learn](../cognitive_learn/get-started.md) does these steps with layers and optimisers.
- [Cognitive Core reference](../cognitive.md) describes the tensor API.
