# Installing Cognitive

## Requirements

- CMake 3.18 or newer
- A C++20 compiler
- spdlog (required)
- Per module or backend: FFmpeg and stb_image (vision), libsndfile (wave), BLAS, LAPACK, Eigen, oneDNN

Ubuntu / Debian packages (install only what you enable):

```bash
sudo apt install cmake g++ libspdlog-dev                      # core
sudo apt install libopenblas-dev liblapack-dev libeigen3-dev libdnnl-dev   # backends
sudo apt install libavformat-dev libavcodec-dev libavutil-dev libswscale-dev libswresample-dev ffmpeg libstb-dev   # vision
sudo apt install libsndfile1-dev                              # wave
```

Without root, `build.sh --try-install ...` puts them in `libraries/` instead (see [BUILD.md](BUILD.md)).

## Install

With the script (core only, into your home directory):

```bash
./build.sh --install --prefix "$HOME/.local"
```

On Windows (cmd.exe):

```bat
build.bat --install --prefix "C:\libs\cognitive"
```

With modules and backends:

```bash
./build.sh --install --prefix "$HOME/.local" --use-dependency learn,vision,wave,blas
```

With plain CMake:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
    -DCOGNITIVE_BUILD_TESTS=OFF -DCOGNITIVE_BUILD_EXAMPLES=OFF -DCOGNITIVE_BUILD_PLAYGROUND=OFF
cmake --build build --parallel
cmake --install build --prefix "$HOME/.local"
```

- System-wide: use `--prefix /usr/local` and run the last step with `sudo`.
- Modules: add `-DCOGNITIVE_USE_VISION=ON` (also `LEARN`, `WAVE`, `BLAS`, `LAPACK`, `EIGEN`, `ONEDNN`). When a module is on, also turn off its `COGNITIVE_BUILD_<MODULE>_TESTS` / `_EXAMPLES`.
- Low on memory? The vision and wave sources are heavy to compile: use `cmake --build build --parallel 2` instead of `build.sh`, which uses all cores.

## Use it in your project

```cmake
cmake_minimum_required(VERSION 3.18)
project(my_app LANGUAGES CXX)

find_package(cognitive 1.0 CONFIG REQUIRED)                 # add: COMPONENTS learn vision wave
add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE cognitive::cognitive)  # add: cognitive::learn, ::vision, ::wave
```

```cpp
#include <cognitive/cognitive.hpp>
#include <iostream>

int main() {
    auto t = cognitive::tensor<float>::zeros({2, 2});
    std::cout << t << '\n';
}
```

```bash
cmake -S . -B build -DCMAKE_PREFIX_PATH="$HOME/.local"
cmake --build build
```

`CMAKE_PREFIX_PATH` is not needed for a standard prefix such as `/usr/local`.

Alternative without installing: `add_subdirectory(path/to/cognitive)` and link the same targets.

## Notes

- Only the modules and backends enabled at build time are installed. To change them, configure again and reinstall into a clean prefix.
- The installed package remembers where its dependencies were. If they came from `libraries/` (`--try-install`, `--force-install`), keep that directory. If they were removed or moved, rebuild and reinstall.
- For BLAS or LAPACK in a non-standard location, pass it to your project too (`CMAKE_PREFIX_PATH` or `BLAS_LIBRARIES` / `LAPACK_LIBRARIES`).
- To build vision and wave as shared libraries, add `-DBUILD_SHARED_LIBS=ON`.

## Uninstall

The install step writes the list of installed files to `install_manifest.txt` in the build directory (`build/Release-install` when using `build.sh`):

```bash
xargs rm -f < build/install_manifest.txt
```
