# Get Started with Cognitive Wave

Mix two notes into a chord and save it as a WAV file.

## Requirements

A C++20 compiler, CMake 3.18 or newer, and spdlog. The module also needs libsndfile; add `-DCOGNITIVE_TRY_INSTALL_SNDFILE=ON` to the first `cmake` command if it is missing.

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
project(chord CXX)

set(COGNITIVE_USE_WAVE ON)
add_subdirectory(cognitive)

add_executable(chord main.cpp)
target_link_libraries(chord PRIVATE cognitive::wave)
```

If Cognitive is already [installed](../INSTALL.md), replace `add_subdirectory(cognitive)` and the `set(COGNITIVE_USE_...)` line with `find_package(cognitive 1.0 CONFIG REQUIRED COMPONENTS wave)`.

## 2. Write the program

`main.cpp`:

```cpp
#include <cognitive_wave/cognitive_wave.hpp>

#include <cstdio>

namespace wave = cognitive::wave;

int main() {
    // Two notes, one second each, mixed into a chord.
    auto a = wave::sine_wave(440.0, 1.0, {.amplitude = 0.5f});
    auto e = wave::sine_wave(659.25, 1.0, {.amplitude = 0.5f});

    auto chord = a.mix(e).window(wave::window_type::hann).normalize(0.9f);
    wave::save_audio(chord, "chord.wav");

    auto back = wave::load_audio("chord.wav");
    std::printf("frames: %zu, rate: %zu Hz, peak: %.2f\n",
                static_cast<std::size_t>(back.frames()), static_cast<std::size_t>(back.sample_rate()),
                static_cast<double>(back.peak()));
}
```

## 3. Build and run

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/chord
```

Output:

```text
frames: 44100, rate: 44100 Hz, peak: 0.90
```

Play `chord.wav` from the folder you ran the program from.

## How it works

1. `sine_wave` makes each note: A (440 Hz) and E (659.25 Hz).
2. `mix` adds them, `window` fades the start and end, and `normalize` sets the peak.
3. `save_audio` writes the file and `load_audio` reads it back.

## Next

- [Cognitive Wave reference](../cognitive_wave.md): generators, operations and formats.
