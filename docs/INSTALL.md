# Installation

## Prerequisites

- A C++20 compiler
- CMake 3.18 or newer
- spdlog 1.9 or newer (the only required third-party library)

## Dependencies

| Dependency | Needed for |
| --- | --- |
| spdlog | Everything |
| FFmpeg, stb_image | Vision |
| libsndfile | Wave |
| BLAS, LAPACK, Eigen 3.3+, oneDNN | Optional accelerators |
| OpenCL | Optional device support |

The Learn module has no extra dependencies.

On Ubuntu or Debian, install only what you enable:

```bash
sudo apt install cmake g++ libspdlog-dev
sudo apt install libopenblas-dev liblapack-dev libeigen3-dev libdnnl-dev
sudo apt install libavformat-dev libavcodec-dev libavutil-dev libswscale-dev libswresample-dev ffmpeg libstb-dev
sudo apt install libsndfile1-dev
```

Without root access, the build can place dependencies in `libraries/` (see [Build](BUILD.md#dependency-resolution)).

## Install with the build script

Linux and macOS:

```bash
./build.sh --install --prefix "$HOME/.local"
./build.sh --install --prefix "$HOME/.local" --use-dependency learn,vision,wave,blas
```

Windows (cmd.exe):

```bat
build.bat --install --prefix "C:\libs\cognitive"
```

## Install with CMake

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
    -DCOGNITIVE_BUILD_TESTS=OFF -DCOGNITIVE_BUILD_EXAMPLES=OFF -DCOGNITIVE_BUILD_PLAYGROUND=OFF
cmake --build build --parallel
cmake --install build --prefix "$HOME/.local"
```

Add modules with `-DCOGNITIVE_USE_LEARN=ON`, `-DCOGNITIVE_USE_VISION=ON` or `-DCOGNITIVE_USE_WAVE=ON`.

## Verify the installation

`main.cpp`:

```cpp
#include <cognitive/cognitive.hpp>
#include <iostream>

int main() {
    auto t = cognitive::tensor<float>::zeros({2, 2});
    std::cout << t << '\n';
}
```

`CMakeLists.txt`:

```cmake
cmake_minimum_required(VERSION 3.18)
project(my_app LANGUAGES CXX)

find_package(cognitive 1.0 CONFIG REQUIRED)   # add: COMPONENTS learn vision wave
add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE cognitive::cognitive)
```

```bash
cmake -S . -B build -DCMAKE_PREFIX_PATH="$HOME/.local"
cmake --build build
./build/my_app
```

You can also skip installation and use `add_subdirectory(path/to/cognitive)`.

## Platform notes

- **Windows:** quote arguments that contain `=` when calling `build.bat`. With multi-configuration generators, the executable is in a configuration subdirectory.
- **Custom BLAS or LAPACK location:** pass it to your project too (`CMAKE_PREFIX_PATH`, `BLAS_LIBRARIES` or `LAPACK_LIBRARIES`).
- **Dependencies under `libraries/`:** the installed package remembers their location, so keep that directory.
- **Changing modules or backends:** reconfigure and install into a clean prefix.

## Uninstall

The build directory contains `install_manifest.txt` (`build/Release-install` with `build.sh`):

```bash
xargs rm -f < build/install_manifest.txt
```
