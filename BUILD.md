# Build Script (`build.sh`)

`build.sh` is a thin wrapper around CMake. It reads a few friendly options, turns them into CMake definitions, configures the project, and builds it. Everything it does can also be done with `cmake` directly (see [README.md](README.md#build)).

It runs on Linux and macOS with bash. On Windows, use CMake directly; `build.bat` is currently an empty file.

## What it does

1. Parses the options and checks dependency names against the supported lists. A typo stops the script before CMake runs.
2. Builds CMake arguments, for example:
   - `--use-dependency blas` becomes `-DCOGNITIVE_USE_BLAS=ON`
   - `--try-install eigen` becomes `-DCOGNITIVE_TRY_INSTALL_EIGEN=ON`
   - `--force-install spdlog` becomes `-DCOGNITIVE_FORCE_INSTALL_SPDLOG=ON`
   - `--dependency-root ffmpeg=/opt/ffmpeg` becomes `-DCOGNITIVE_FFMPEG_ROOT=/opt/ffmpeg`
   - `--dependency-dir dir` becomes `-DCOGNITIVE_DEPENDENCY_DIR=dir`
3. Prints a summary of the configuration and runs the CMake configure step.
4. Runs the build with `--parallel`, for all targets or only the ones you name.

The project root is the folder that contains `build.sh`, so the script can be started from anywhere.

## Output folders

Each build type has its own folder, so Release and Debug never mix:

```text
build/Release/    default (--release)
build/Debug/      with --debug
```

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

Supported names for `--try-install` and `--force-install`: `all`, `spdlog`, `stb_image`, `eigen`, `blas`, `lapack`, `onednn`, `ffmpeg`.

Supported names for `--dependency-root`: `spdlog`, `stb_image`, `eigen`, `blas`, `lapack`, `onednn`, `ffmpeg`.

### Enabling features

| Option | Meaning |
| --- | --- |
| `--use-dependency <list>` | Enable accelerators or modules. Supported: `blas`, `lapack`, `eigen`, `onednn`, `vision`. `lapack` implies `blas`. `vision` builds `cognitive_vision` (images and video). |

### Targets

| Option | Meaning |
| --- | --- |
| `--target <list>` | Build only the named CMake targets. Example: `--target test,benchmark`. Without it, everything is built. |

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

# Vision module with your own FFmpeg
./build.sh --use-dependency vision --dependency-root ffmpeg=/opt/ffmpeg

# Build and run only the tests
./build.sh --use-dependency blas,lapack --target test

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
