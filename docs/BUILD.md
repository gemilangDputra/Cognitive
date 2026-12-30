# Building Cognitive

See [Installation](INSTALL.md) for prerequisites.

## Build system

Cognitive uses CMake. `build.sh` (Linux, macOS) and `build.bat` (Windows) are wrappers around it.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build
```

With the script:

```bash
./build.sh
ctest --test-dir build/Release
```

## Script options

| Option | Meaning |
|---|---|
| `--release` (default), `--debug` | Build type; output goes to `build/Release` or `build/Debug` |
| `--generator <name>` | CMake generator |
| `--use-dependency <list>` | Enable `blas`, `lapack`, `eigen`, `onednn`, `opencl`, `learn`, `vision`, `wave` |
| `--try-install <list>` | Install missing dependencies with the package manager into the dependency directory |
| `--force-install <list>` | Clone and build missing dependencies |
| `--dependency-root <name=path,...>` | Use your own copy of a dependency |
| `--dependency-dir <path>` | Where dependencies go (default `libraries/`) |
| `--sanitizer <list>` | `address`, `thread`, `undefined` (`address` and `thread` cannot be combined) |
| `--target <list>` | Build selected targets; `none` configures only |
| `--install`, `--prefix <path>` | Install the library |
| `--help` | Print help |

Lists are comma-separated without spaces.

## CMake options

| Option | Default | Meaning |
|---|---|---|
| `COGNITIVE_USE_LEARN` / `VISION` / `WAVE` | `OFF` | Build a module |
| `COGNITIVE_USE_BLAS` | `OFF` | BLAS backend |
| `COGNITIVE_USE_LAPACK` | `OFF` | LAPACK backend (implies BLAS) |
| `COGNITIVE_USE_EIGEN` | `OFF` | Eigen backend |
| `COGNITIVE_USE_ONEDNN` | `OFF` | oneDNN backend |
| `COGNITIVE_USE_OPENCL` | `OFF` | OpenCL device support |
| `COGNITIVE_BUILD_TESTS`, `_EXAMPLES`, `_PLAYGROUND` | `ON` if top-level | Developer targets |
| `COGNITIVE_BUILD_LEARN_TESTS`, `_VISION_TESTS`, `_WAVE_TESTS` | `ON` if top-level | Module tests |
| `COGNITIVE_BUILD_VISION_EXAMPLES`, `_WAVE_EXAMPLES` | `ON` if top-level | Module examples |
| `COGNITIVE_INSTALL` | `ON` if top-level | Install rules |
| `COGNITIVE_SANITIZER` | empty | Sanitizers for tests and examples |
| `COGNITIVE_VERBOSE` | `ON` if top-level | Informational configure messages |
| `BUILD_SHARED_LIBS` | CMake default | Shared Vision and Wave libraries |

## Dependency resolution

The build looks for a system installation first. Missing dependencies can then be provided:

| Option | Effect |
|---|---|
| `COGNITIVE_TRY_INSTALL_<NAME>` / `_ALL` | Package manager, unpacked into the dependency directory |
| `COGNITIVE_FORCE_INSTALL_<NAME>` / `_ALL` | Clone and build from source |
| `COGNITIVE_<NAME>_ROOT` | Use the given location |
| `COGNITIVE_DEPENDENCY_DIR` | Dependency directory |
| `COGNITIVE_VISION_DEPENDENCY_DIR`, `COGNITIVE_WAVE_DEPENDENCY_DIR` | Per-module override |
| `COGNITIVE_PACKAGE_MANAGER` | `auto`, `none`, `pacman`, `pkg`, `apk`, `apt`, `dnf`, `brew` |

`<NAME>` is one of `SPDLOG`, `EIGEN`, `BLAS`, `LAPACK`, `ONEDNN`, `FFMPEG`, `STB_IMAGE`, `SNDFILE`. stb_image is built from source by default when missing.

## Common configurations

```bash
./build.sh --use-dependency blas,lapack,eigen,onednn
./build.sh --use-dependency learn
./build.sh --use-dependency vision --try-install ffmpeg,stb_image
./build.sh --use-dependency wave --try-install sndfile
./build.sh --use-dependency opencl
./build.sh --debug --sanitizer address,undefined
```

The generated header `<cognitive/config.hpp>` records what was built (`COGNITIVE_HAS_BLAS`, `cognitive::config::has_blas`, and so on).

## Troubleshooting

| Problem | Solution |
|---|---|
| Configure stops because spdlog is missing | Install it, or set `-DCOGNITIVE_FORCE_INSTALL_SPDLOG=ON` |
| `... is not enabled: configure with -DCOGNITIVE_USE_LEARN=ON` | Enable the module and link its target |
| Compiler runs out of memory | `cmake --build build --parallel 2` |
| A named backend reports that it is not compiled in | Enable the matching `COGNITIVE_USE_*` option |
| A video codec is unavailable | It depends on how your FFmpeg was built |
| OpenCL kernel file not found | Set `COGNITIVE_OPENCL_KERNEL_DIR` to the directory with the `.cl` files |
| Sanitizer tests exit at start on Windows (`0xc0000135`) | Add the sanitizer runtime DLL directory to `PATH` |
