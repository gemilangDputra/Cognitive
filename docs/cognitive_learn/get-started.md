# Get Started with Cognitive Learn

Train a small network that sorts numbers into five clusters.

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
project(clusters CXX)

set(COGNITIVE_USE_LEARN ON)
add_subdirectory(cognitive)

add_executable(clusters main.cpp)
target_link_libraries(clusters PRIVATE cognitive::learn)
```

If Cognitive is already [installed](../INSTALL.md), replace `add_subdirectory(cognitive)` and the `set(COGNITIVE_USE_...)` line with `find_package(cognitive 1.0 CONFIG REQUIRED COMPONENTS learn)`.

## 2. Write the program

`main.cpp`:

```cpp
#include <cognitive_learn/nn/containers/sequential.hpp>
#include <cognitive_learn/nn/layers/linear.hpp>
#include <cognitive_learn/nn/layers/relu.hpp>
#include <cognitive_learn/nn/layers/softmax.hpp>
#include <cognitive_learn/nn/trainer.hpp>
#include <cognitive_learn/optimizer/sgd.hpp>
#include <cognitive_learn/loss/categorical_cross_entropy.hpp>

#include <cstdio>
#include <random>
#include <vector>

using namespace cognitive;
using namespace cognitive::learn;

// Five clusters centred at -4, -2, 0, 2, 4. Input {1, 1}, one-hot target {5, 1}.
std::vector<nn::sample<float>> make_clusters(std::size_t per_class, float std_dev, unsigned seed) {
    std::mt19937 rng{seed};
    std::normal_distribution<float> noise(0.0f, std_dev);
    std::vector<nn::sample<float>> data;
    for (int c = 0; c < 5; ++c) {
        const float centre = -4.0f + 2.0f * static_cast<float>(c);
        for (std::size_t i = 0; i < per_class; ++i) {
            std::vector<float> x{centre + noise(rng)};
            std::vector<float> onehot(5, 0.0f);
            onehot[c] = 1.0f;
            data.push_back({tensor<float>::from_flat({1, 1}, x), tensor<float>::from_flat({5, 1}, onehot)});
        }
    }
    return data;
}

int main() {
    cognitive::random::seed(42);   // reproducible initial weights
    const auto train = make_clusters(200, 0.4f, 1);
    const auto test = make_clusters(50, 0.4f, 2);

    nn::sequential model{nn::linear<float>(1, 16), nn::relu<float>{},
                         nn::linear<float>(16, 5), nn::softmax<float>(0)};

    auto loss = [](const tensor<float>& p, const tensor<float>& t) {
        return loss::categorical_cross_entropy(p, t, loss::reduction::mean, 0);
    };
    optimizer::sgd<float> opt(optimizer::sgd_config<float>{0.1f, 0.9f});

    nn::trainer trainer(model, loss, opt);
    std::mt19937 rng{7};
    const auto losses = trainer.fit(train, 30, 16, rng);
    std::printf("loss: %.4f -> %.4f\n", losses.front(), losses.back());

    const auto m = trainer.evaluate(test, 16);
    std::printf("test loss %.4f, accuracy %.1f%%\n", m.loss, 100.0 * m.accuracy);
    std::printf("class of x = 1.5: %d\n", trainer.predict(tensor<float>::from_flat({1, 1}, std::vector<float>{1.5f})));
}
```

## 3. Build and run

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/clusters
```

Output:

```text
loss: 0.5992 -> 0.0662
test loss 0.0287, accuracy 99.6%
class of x = 1.5: 3
```

## How it works

1. **Data.** Each sample is an input `{1, 1}` and a one-hot target `{5, 1}`.
2. **Model.** `sequential` runs the layers in order.
3. **Training.** The trainer connects the model, the loss and the optimiser.
4. **Test.** `evaluate` measures loss and accuracy on new data.

## Next

- [Cognitive Learn reference](../cognitive_learn.md): layers, losses, optimisers and the trainer.
