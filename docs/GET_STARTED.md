# Get Started

Train a small network that tells three sounds apart: sine, square and sawtooth waves. It uses two modules together, **wave** (makes the sounds) and **learn** (trains the network). The program creates its own data, so there is nothing to download.

On Windows the program is `build\first_model.exe` with Ninja or MinGW.

## Requirements

A C++20 compiler, CMake 3.18 or newer, and spdlog. The wave module also needs libsndfile; add `-DCOGNITIVE_TRY_INSTALL_SNDFILE=ON` to the first `cmake` command if it is missing.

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
project(first_model CXX)

set(COGNITIVE_USE_LEARN ON)
set(COGNITIVE_USE_WAVE ON)
add_subdirectory(cognitive)

add_executable(first_model main.cpp)
target_link_libraries(first_model PRIVATE cognitive::learn cognitive::wave)
```

If Cognitive is already [installed](INSTALL.md), replace `add_subdirectory(cognitive)` and the `set(COGNITIVE_USE_...)` lines with `find_package(cognitive 1.0 CONFIG REQUIRED COMPONENTS learn wave)`.

## 2. Write the program

`main.cpp`:

```cpp
#include <cognitive_learn/loss/categorical_cross_entropy.hpp>
#include <cognitive_learn/nn/containers/sequential.hpp>
#include <cognitive_learn/nn/layers/linear.hpp>
#include <cognitive_learn/nn/layers/relu.hpp>
#include <cognitive_learn/nn/layers/softmax.hpp>
#include <cognitive_learn/nn/trainer.hpp>
#include <cognitive_learn/optimizer/adam.hpp>
#include <cognitive_wave/cognitive_wave.hpp>

#include <cstdio>
#include <random>
#include <vector>

using namespace cognitive;
using namespace cognitive::learn;
namespace wave = cognitive::wave;

constexpr std::size_t frames = 64;   // 10 ms at 6400 Hz

// One short sound: class 0 = sine, 1 = square, 2 = sawtooth.
tensor<float> make_wave(int kind, std::mt19937& rng) {
    std::uniform_real_distribution<double> frequency(200.0, 400.0);
    std::uniform_real_distribution<double> phase(0.0, 6.283185307179586);

    const double f = frequency(rng);
    const wave::periodic_options options{.sample_rate = 6400, .amplitude = 0.8f, .phase = phase(rng)};
    auto sound = kind == 0 ? wave::sine_wave(f, 0.01, options)
               : kind == 1 ? wave::square_wave(f, 0.01, options)
                           : wave::sawtooth_wave(f, 0.01, options);

    auto noise = wave::white_noises(0.01, {.sample_rate = 6400, .amplitude = 0.05f,
                                           .seed = static_cast<std::uint64_t>(rng())});
    return tensor<float>::from_flat({frames, 1}, sound.mix(noise).to_vector());
}

std::vector<nn::sample<float>> make_data(std::size_t per_class, unsigned seed) {
    std::mt19937 rng{seed};
    std::vector<nn::sample<float>> data;
    for (std::size_t i = 0; i < per_class; ++i) {
        for (int kind = 0; kind < 3; ++kind) {
            std::vector<float> onehot(3, 0.0f);
            onehot[kind] = 1.0f;
            data.push_back({make_wave(kind, rng), tensor<float>::from_flat({3, 1}, onehot)});
        }
    }
    return data;
}

int main() {
    cognitive::random::seed(42);
    const auto train = make_data(600, 1);
    const auto test = make_data(100, 2);   // sounds the model has never seen

    nn::sequential model{nn::linear<float>(frames, 64), nn::relu<float>{},
                         nn::linear<float>(64, 32), nn::relu<float>{},
                         nn::linear<float>(32, 3), nn::softmax<float>(0)};

    auto loss = [](const tensor<float>& p, const tensor<float>& t) {
        return loss::categorical_cross_entropy(p, t, loss::reduction::mean, 0);
    };
    optimizer::adam<float> opt(optimizer::adam_config<float>{0.005f});

    nn::trainer trainer(model, loss, opt);
    std::mt19937 rng{7};
    const auto losses = trainer.fit(train, 30, 32, rng);
    std::printf("loss: %.4f -> %.4f\n", losses.front(), losses.back());

    const auto result = trainer.evaluate(test, 32);
    std::printf("test accuracy: %.1f%%\n", 100.0 * result.accuracy);

    const char* names[] = {"sine", "square", "sawtooth"};
    std::mt19937 fresh{123};
    for (int kind = 0; kind < 3; ++kind) {
        const int guess = trainer.predict(make_wave(kind, fresh));
        std::printf("actual %-8s predicted %s\n", names[kind], names[guess]);
    }
}
```

## 3. Build and run

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/first_model
```

The output looks like this (exact numbers can differ between platforms):

```text
loss: 0.9143 -> 0.0001
test accuracy: 100.0%
actual sine     predicted sine
actual square   predicted square
actual sawtooth predicted sawtooth
```

## How it works

1. **Data.** Each sound is 64 samples with a random frequency (200 to 400 Hz), a random phase and a little noise. The target is one-hot: `{3, 1}`.
2. **Model.** Two hidden layers with ReLU, then `softmax` to get one probability per class.
3. **Training.** `trainer.fit` runs 30 epochs with batches of 32, using Adam.
4. **Test.** `evaluate` and `predict` use sounds that were not used for training.

## Next

Continue with one module:

- [Core](cognitive/get-started.md): tensors and autograd.
- [Learn](cognitive_learn/get-started.md): train a network.
- [Vision](cognitive_vision/get-started.md): images and edge detection.
- [Wave](cognitive_wave/get-started.md): make and save audio.
