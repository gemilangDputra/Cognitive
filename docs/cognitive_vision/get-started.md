# Get Started with Cognitive Vision

Draw a square, save it, load it back and detect its edges.

## Requirements

A C++20 compiler, CMake 3.18 or newer, and spdlog. The module also needs FFmpeg and stb_image; add `-DCOGNITIVE_TRY_INSTALL_FFMPEG=ON -DCOGNITIVE_TRY_INSTALL_STB_IMAGE=ON` to the first `cmake` command if they are missing.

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
project(edges CXX)

set(COGNITIVE_USE_VISION ON)
add_subdirectory(cognitive)

add_executable(edges main.cpp)
target_link_libraries(edges PRIVATE cognitive::vision)
```

If Cognitive is already [installed](../INSTALL.md), replace `add_subdirectory(cognitive)` and the `set(COGNITIVE_USE_...)` line with `find_package(cognitive 1.0 CONFIG REQUIRED COMPONENTS vision)`.

## 2. Write the program

`main.cpp`:

```cpp
#include <cognitive_vision/cognitive_vision.hpp>

#include <cstdint>
#include <cstdio>
#include <vector>

namespace vision = cognitive::vision;

int main() {
    // Draw a white square on a black 128 x 128 picture, so no input file is needed.
    std::vector<std::uint8_t> pixels(128 * 128 * 3, 0);
    for (int y = 32; y < 96; ++y)
        for (int x = 32; x < 96; ++x)
            for (int c = 0; c < 3; ++c) pixels[(y * 128 + x) * 3 + c] = 255;

    auto picture = vision::image::from_u8(pixels, 128, 128, 3);
    vision::save_image(picture, "square.png");

    auto gray   = vision::color::to_grayscale(vision::load_image("square.png"));
    auto smooth = vision::filter::gaussian_blur(gray, 5, 1.2);
    auto edges  = vision::edge::canny(smooth, 50, 150);
    vision::save_image(edges, "edges.png");

    std::printf("center = %.0f, edge pixels = %.0f\n",
                static_cast<double>(edges.at(64, 64)),
                static_cast<double>(edges.data().sum().item() / 255.0f));
}
```

## 3. Build and run

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/edges
```

Output:

```text
center = 0, edge pixels = 252
```

Open `square.png` and `edges.png` in the folder you ran the program from.

## How it works

1. `from_u8` turns raw bytes into an image.
2. The picture is converted to grayscale and blurred to reduce noise.
3. `canny` returns a mask: 255 on edges and 0 elsewhere.

## Next

- [Cognitive Vision reference](../cognitive_vision.md): all operations and video.
