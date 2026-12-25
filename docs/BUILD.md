# Build Scripts (`build.sh` and `build.bat`)

`build.sh` (Linux and macOS) and `build.bat` (Windows) are thin wrappers around CMake with the same options. It reads a few friendly options, turns them into CMake definitions, configures the project, and builds it (and installs it with `--install`). Everything it does can also be done with `cmake` directly (see [Using CMake directly](#using-cmake-directly)).

`build.sh` runs with bash. `build.bat` runs in cmd.exe (and PowerShell as `.\build.bat`). The examples below use `./build.sh`; on Windows write `build.bat` instead.

**cmd.exe quoting.** cmd.exe cuts an unquoted argument at commas and equals signs. Lists such as `--use-dependency blas,lapack` still work, because the pieces are joined again, but a value with an equals sign must be quoted: `build.bat --dependency-root "ffmpeg=C:\libs\ffmpeg"`. A generator name with spaces is quoted too: `--generator "Visual Studio 17 2022"`. Backslashes in paths are turned into slashes for CMake. The project root is the folder of `build.bat`.

## What it does

1. Parses the options and checks dependency names and sanitizer names against the supported lists. A typo stops the script before CMake runs.
2. Builds CMake arguments, for example:
   - `--use-dependency blas` becomes `-DCOGNITIVE_USE_BLAS=ON`
   - `--try-install eigen` becomes `-DCOGNITIVE_TRY_INSTALL_EIGEN=ON`
   - `--force-install spdlog` becomes `-DCOGNITIVE_FORCE_INSTALL_SPDLOG=ON`
   - `--dependency-root ffmpeg=/opt/ffmpeg` becomes `-DCOGNITIVE_FFMPEG_ROOT=/opt/ffmpeg`
   - `--dependency-dir dir` becomes `-DCOGNITIVE_DEPENDENCY_DIR=dir`
   - `--sanitizer address,undefined` becomes `-DCOGNITIVE_SANITIZER=address,undefined`
3. Prints a summary of the configuration and runs the CMake configure step.
4. Runs the build with `--parallel`, for all targets or only the ones you name.

The project root is the folder that contains the script, so the script can be started from anywhere.

## Output folders

Each build type has its own folder, so Release and Debug never mix:

```text
build/Release/                 default (--release)
build/Debug/                   with --debug
build/Debug-address+undefined/ with --debug --sanitizer address,undefined
```

A sanitizer build gets its own folder too, so its CMake cache never mixes with a normal build.

Installed and built dependencies go to `libraries/` unless you change it with `--dependency-dir`.

## Options

### Build type

| Option | Meaning |
| --- | --- |
| `--release` | Release build (default) |
| `--debug` | Debug build |

### Generator

| Option | Meaning |
| --- | --- |
| `--generator <name>` | CMake generator, for example `Ninja` or `"Unix Makefiles"`. Without it, CMake chooses its default. |

### Dependencies

For each dependency, the lookup order is: system installation, then the package manager (`--try-install`), then a git clone and build (`--force-install`). A required dependency that is still missing stops the configure step with an error. An optional one only produces a warning.

| Option | Meaning |
| --- | --- |
| `--try-install <list>` | Install missing dependencies with the package manager. Packages are unpacked into the dependencies directory, so nothing is installed system wide and no root access is needed. |
| `--force-install <list>` | Clone and build missing dependencies from source. This is the last resort. Large libraries (blas, lapack, onednn, ffmpeg) produce a warning first because the build can take a long time. Logs go to the dependencies directory. |
| `--dependency-root <name=path[,...]>` | Use your own copy of a dependency. Nothing is searched or installed for it. Example: `--dependency-root ffmpeg=/opt/ffmpeg` |
| `--dependency-dir <path>` | Where installs and builds go. Default: `libraries/` |

Supported names for `--try-install` and `--force-install`: `all`, `spdlog`, `stb_image`, `eigen`, `blas`, `lapack`, `onednn`, `ffmpeg`, `sndfile`.

Supported names for `--dependency-root`: `spdlog`, `stb_image`, `eigen`, `blas`, `lapack`, `onednn`, `ffmpeg`, `sndfile`.

### Enabling features

| Option | Meaning |
| --- | --- |
| `--use-dependency <list>` | Enable accelerators or modules. Supported: `blas`, `lapack`, `eigen`, `onednn`, `vision`, `learn`, `wave`. `lapack` implies `blas`. `vision` builds `cognitive_vision` (images and video), `learn` builds `cognitive_learn` (neural networks), `wave` builds `cognitive_wave` (signals and audio; needs libsndfile). |

### Sanitizers

| Option | Meaning |
| --- | --- |
| `--sanitizer <list>` | Build the tests and examples with sanitizers. Supported: `address`, `thread`, `undefined`. Combine them with commas, for example `address,undefined`. `address` and `thread` cannot be combined. |

The sanitizer applies to the tests and examples of this project, through the `COGNITIVE_SANITIZER` CMake option. Use a separate build folder for it (the script does this for you).

### Targets

| Option | Meaning |
| --- | --- |
| `--target <list>` | Build only the named CMake targets. Example: `--target test,benchmark`. Without it, everything is built. |
| `--target none` | Configure only: generate the build files without building. `none` must be the only value. |

### Install

| Option | Meaning |
| --- | --- |
| `--install` | Build the library without tests, examples and playground, then install it. Uses its own folder, `build/<type>-install/`. Cannot be combined with `--target` or `--sanitizer`. |
| `--prefix <path>` | Where to install. Needs `--install`. Default: the CMake default (`/usr/local`, or `Program Files` on Windows). |

See [INSTALL.md](INSTALL.md) for how to use the installed library.

### General

| Option | Meaning |
| --- | --- |
| `--help` | Print the help and exit |

Lists are comma-separated with no spaces: `--try-install blas,eigen`.

An option that needs a value stops the script if the value is missing, and an unknown option stops it with a hint to run `--help`.

## Examples

```bash
# Default Release build with the native kernels only
./build.sh

# Debug build with Ninja
./build.sh --debug --generator Ninja

# Install BLAS and Eigen with the package manager, then build with them
./build.sh --try-install blas,eigen --use-dependency blas,eigen

# Build spdlog from source if it is not on the system
./build.sh --force-install spdlog

# Vision module with FFmpeg installed into libraries/
./build.sh --use-dependency vision --try-install ffmpeg,stb_image

# Learn module, configure only
./build.sh --use-dependency learn --target none

# Wave module, installing libsndfile when it is missing
./build.sh --use-dependency wave --try-install sndfile

# Vision module with your own FFmpeg
./build.sh --use-dependency vision --dependency-root ffmpeg=/opt/ffmpeg

# Build and run only the tests
./build.sh --use-dependency blas,lapack --target test

# Debug build with AddressSanitizer and UndefinedBehaviorSanitizer
./build.sh --debug --sanitizer address,undefined --target test

# Everything at once
./build.sh \
    --release \
    --generator Ninja \
    --try-install all \
    --force-install spdlog,stb_image \
    --use-dependency blas,lapack,eigen,onednn,vision \
    --target test,benchmark
```

After a build, run the tests from the build folder:

```bash
ctest --test-dir build/Release
```

## Notes

- `--try-install` and `--dependency-dir` only control where packages go. `--try-install` never changes the system.
- `--dependency-root` takes precedence: nothing is searched or installed for that dependency.
- Dependencies that were installed or built into an earlier `--dependency-dir` are not moved. Pass the same directory on later runs, or install them again into the new one.
- The video functions of the vision module use FFmpeg. Get it with `--try-install ffmpeg` or point to your own copy with `--dependency-root ffmpeg=...`. Which encoders work (for example libx264) depends on how that FFmpeg was built.
- The script calls `cmake` from your `PATH`. Check the version with `cmake --version`; the project needs CMake 3.18 or newer.
- A sanitizer build on Windows needs the sanitizer runtime DLLs (`libasan-*.dll`, `libubsan-*.dll`) to be found when the tests run. In MSYS2, put `D:\Developers\apps\msys2\ucrt64\bin` on `PATH`, or the tests exit at start with `0xc0000135`.
- `leak` is not a separate option. With `address` on Linux, LeakSanitizer runs too. It is not available on Windows.

## Using CMake directly

```bash
cmake -S . -B build
cmake --build build
ctest --test-dir build
```

### With Accelerators

```bash
cmake -S . -B build \
    -DCOGNITIVE_USE_BLAS=ON \
    -DCOGNITIVE_USE_ONEDNN=ON

cmake --build build
```

### With Vision (Images and Video)

```bash
cmake -S . -B build \
    -DCOGNITIVE_USE_VISION=ON \
    -DCOGNITIVE_TRY_INSTALL_FFMPEG=ON

cmake --build build
```

Video reading and writing (`save_video`, `load_video`, `video_writer`) needs FFmpeg with the codecs you plan to use. `mpeg4` and `mjpeg` are usually built in; `libx264` and `libx265` depend on how FFmpeg was compiled. See [cognitive_vision](cognitive_vision.md).

### With Learn (Neural Networks)

```bash
cmake -S . -B build -DCOGNITIVE_USE_LEARN=ON
cmake --build build
```

### With Wave (Signals and Audio)

```bash
cmake -S . -B build -DCOGNITIVE_USE_WAVE=ON
cmake --build build
```

Needs libsndfile (`-DCOGNITIVE_TRY_INSTALL_SNDFILE=ON` installs it). See [cognitive_wave](cognitive_wave.md).

### CMake Options

| Option | Default | Meaning |
| --- | --- | --- |
| `COGNITIVE_USE_BLAS` | `OFF` | Enable BLAS acceleration |
| `COGNITIVE_USE_LAPACK` | `OFF` | Enable LAPACK integration (implies BLAS) |
| `COGNITIVE_USE_ONEDNN` | `OFF` | Enable the oneDNN backend |
| `COGNITIVE_USE_EIGEN` | `OFF` | Enable Eigen integration |
| `COGNITIVE_USE_VISION` | `OFF` | Build [`cognitive_vision`](cognitive_vision.md) (images and video); headers are `<cognitive_vision/cognitive_vision.hpp>` |
| `COGNITIVE_USE_LEARN` | `OFF` | Build [`cognitive_learn`](cognitive_learn.md) (neural networks) |
| `COGNITIVE_USE_WAVE` | `OFF` | Build [`cognitive_wave`](cognitive_wave.md) (signals and audio files); needs libsndfile |
| `COGNITIVE_TRY_INSTALL_<NAME>` / `_ALL` | `OFF` | Install a missing dependency (`SPDLOG`, `EIGEN`, `BLAS`, `LAPACK`, `ONEDNN`, `FFMPEG`, `STB_IMAGE`, `SNDFILE`) with the package manager, into `libraries/` only (never system wide) |
| `COGNITIVE_FORCE_INSTALL_<NAME>` / `_ALL` | `OFF` (`ON` for stb_image) | Clone and build a missing dependency from source; large libraries (BLAS, LAPACK, oneDNN, ffmpeg) work too but warn first because it can take long |
| `COGNITIVE_<NAME>_ROOT` | none | Use your own copy of a dependency; nothing is searched or installed for it |
| `COGNITIVE_INSTALL` | `ON` top-level | Generate the install rules and the CMake package (see [INSTALL.md](INSTALL.md)) |
| `COGNITIVE_DEPENDENCY_DIR` | `libraries/` | Where installed or built dependencies go |
| `COGNITIVE_PACKAGE_MANAGER` | `auto` | Package manager used by `TRY_INSTALL`: `auto`, `none`, `pacman`, `pkg`, `apk`, `apt`, `dnf` or `brew` |
| `COGNITIVE_BUILD_TESTS` | `ON` top-level | Build the test suite |
| `COGNITIVE_BUILD_EXAMPLES` | `ON` top-level | Build the examples |
| `COGNITIVE_BUILD_PLAYGROUND` | `ON` top-level | Build the developer Playground |
| `COGNITIVE_BUILD_VISION_TESTS` | `ON` top-level | Build the vision tests (`tests_vision/`, separate from `tests/`); only when `COGNITIVE_USE_VISION` is ON |
| `COGNITIVE_BUILD_VISION_EXAMPLES` | `ON` top-level | Build the vision examples (`examples_vision/`, separate from `examples/`); only when `COGNITIVE_USE_VISION` is ON |
| `COGNITIVE_BUILD_LEARN_TESTS` | `ON` top-level | Build the learn tests (`tests_learn/`, separate from `tests/`); only when `COGNITIVE_USE_LEARN` is ON |
| `COGNITIVE_BUILD_WAVE_TESTS` / `_EXAMPLES` | `ON` top-level | Build `tests_wave/` / `examples_wave/`; only when `COGNITIVE_USE_WAVE` is ON |
| `COGNITIVE_SANITIZER` | none | Enable the `address`, `undefined`, or `thread` sanitizer |
| `COGNITIVE_VERBOSE` | `ON` top-level | Print informational configure messages |

When Cognitive is added to another project with `add_subdirectory()` or `FetchContent`, tests, examples and verbose output are off by default.

Every directory in `include/` is a module. `include/cognitive/` is the main module and is always on; any other one, such as `include/cognitive_vision/`, holds its own headers, `src/` and `CMakeLists.txt`, and its compiled library (`cognitive_vision`) exists only when you switch it on at configure time. `<cognitive/config.hpp>` records what is on (`COGNITIVE_HAS_VISION`).

The CMake code is split into managers and one-file plug-ins for backends, dependencies and modules. See [docs/CMAKE.md](CMAKE.md) for the layout and for how to add a backend or a module.

### Developer Playground

The Playground is a development-only target. It is intended for experimenting with the library, testing ideas, and running temporary development code. It is not required to use Cognitive as a dependency, and it can be disabled for normal library builds.

Build it:

```bash
cmake -S . -B build \
    -DCOGNITIVE_BUILD_PLAYGROUND=ON

cmake --build build --target playground
```

Run it:

```bash
./build/playground/playground
```

## Dependencies

Cognitive uses a combination of required and optional dependencies.

| Dependency | Requirement | Purpose |
| --- | --- | --- |
| C++20 compiler | Required | Language standard |
| CMake >= 3.18 | Required | Build configuration |
| spdlog >= 1.9 | Required | Logging and reporting system |
| BLAS | Optional | Accelerated numerical operations |
| oneDNN | Optional | Optimized tensor operations |
| Eigen | Optional | Additional numerical computing dependency |
| LAPACK | Optional | Linear algebra routines |
| FFmpeg | Optional (Vision) | Reading and writing video files |
| stb_image | Optional (Vision) | Loading and saving image files |
| libsndfile | Optional (Wave) | Reading and writing audio files |

`spdlog` is the only mandatory third-party library. If it is not on the system, configure with `-DCOGNITIVE_TRY_INSTALL_SPDLOG=ON` (package manager) or `-DCOGNITIVE_FORCE_INSTALL_SPDLOG=ON` (clone and build); without either, configuring stops with a fatal error that says so.

Optional backends and dependencies are only enabled when explicitly requested.
