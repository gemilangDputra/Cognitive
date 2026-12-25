# CMake (`cmake/`)

The top-level `CMakeLists.txt` only states the order of the steps. The logic lives here, one concern per file.

```text
cmake/
  log/            LogCodes, LogMessages, LogManager     cognitive_log(...)
  utils/          Registry, Process, gitclone,          shared helpers
                  GenerateHeader, Toolchain, Testing
  managers/       Option, Dependency, Backend, Version, cognitive_setup_*()
                  Config, Target, Module, Development,
                  Summary, Install
  dependencies/   Spdlog, Threads, FFmpeg, StbImage     libraries, one file each (core ones and module ones)
  backends/       BLAS, LAPACK, Eigen, OneDNN           optional accelerators, one file each
  modules/        Vision, Learn, Wave                   optional modules, one file each
  templates/      *.hpp.in, cognitiveConfig.cmake.in    generated headers, installed package
```

Order of the steps (see `CMakeLists.txt`):
options, logging, dependencies, backends, version header, config header, library target, modules, install rules, development tools, summary.

## Plug-ins: one file each

Dependencies, backends and modules are discovered by name: every `<Name>.cmake` in the directory is loaded by its manager, and the manager calls a function whose name follows the file name.

| Directory | Entry function | Called when |
| --- | --- | --- |
| `dependencies/<Name>.cmake` | `cognitive_dependency_<name>()` | always |
| `backends/<Name>.cmake` | `cognitive_backend_<name>()` | `COGNITIVE_USE_<NAME>` is ON |
| `modules/<Name>.cmake` | `cognitive_module_<name>()` | `COGNITIVE_USE_<NAME>` is ON |

A plug-in declares its own options at file scope and reports what it found:

```cmake
cognitive_link_target(<imported target>)   # the cognitive target will link it
cognitive_enable_feature(<FEATURE>)        # becomes COGNITIVE_HAS_<FEATURE> in config.hpp
```

### Add a backend

1. Create `cmake/backends/Foo.cmake`:

   ```cmake
   option(COGNITIVE_USE_FOO "Link Foo" OFF)

   function(cognitive_backend_foo)
       find_package(Foo QUIET)
       if(NOT TARGET Foo::Foo)
           cognitive_log(FATAL_ERROR BACKEND 009 "backend=Foo" "reason=Foo not found")
           return()
       endif()
       cognitive_link_target(Foo::Foo)
       cognitive_enable_feature(FOO)
   endfunction()
   ```

2. Add `#cmakedefine01 COGNITIVE_HAS_FOO` (and `has_foo`) to `templates/cognitive.config.hpp.in`.
3. Use `COGNITIVE_HAS_FOO` / `config::has_foo` from C++.

The option, the link, the summary line and the `-DCOGNITIVE_USE_FOO=ON` switch need no other edit.

### Add a dependency

Create `cmake/dependencies/Foo.cmake` (or declare it inside the backend file that needs it). See `Spdlog.cmake` (git build with CMake), `StbImage.cmake` (header only) and `FFmpeg.cmake` (large library):

```cmake
cognitive_declare_dependency(foo [CORE] [LARGE] [AUTO_INSTALL]
    FIND cognitive_find_foo                 # function(... out_found out_targets out_version)
    PACKAGES pacman=foo apt=libfoo-dev      # package name per package manager
    GIT_URL https://example.com/foo.git GIT_TAG v1.0
    BUILD cmake BUILD_ARGS -DFOO_TESTS=OFF) # cmake | autotools | headers
```

`CORE` dependencies are required and linked to `cognitive`. Others are asked for by a module or backend with `cognitive_resolve_dependency(foo REQUIRED|OPTIONAL)`. `LARGE` marks a big library: `FORCE_INSTALL` still works, but it warns first that building can take a long time. `AUTO_INSTALL` makes `FORCE_INSTALL` default ON (created automatically inside the dependencies directory).

### Add a module

Every directory in `include/` is a module; `include/cognitive/` is the main one and is always on. A new module is the directory `include/cognitive_<name>/`: its public headers sit directly in it (`<cognitive_<name>/cognitive_<name>.hpp>` is an optional convenience header; no other header may depend on it), the sources go in its `src/`, and its own `CMakeLists.txt` builds a library named `cognitive_<name>` that links `cognitive::cognitive`. Then create `cmake/modules/Name.cmake`:

```cmake
option(COGNITIVE_USE_NAME "Build the name module" OFF)

function(cognitive_module_name)
    add_subdirectory("${PROJECT_SOURCE_DIR}/include/cognitive_name" "${PROJECT_BINARY_DIR}/cognitive_name")
endfunction()
```

The user picks the modules when configuring (`-DCOGNITIVE_USE_NAME=ON`). `ConfigManager` turns every module option into `COGNITIVE_HAS_<NAME>` in `<cognitive/config.hpp>`, so the module's umbrella header can refuse to compile when the module is off:

```cpp
#include <cognitive/config.hpp>
#if !COGNITIVE_HAS_NAME
#error "cognitive_name is not enabled in this build: configure with -DCOGNITIVE_USE_NAME=ON"
#endif
```

The module's tests go in `tests_vision/`-style folders at the project root (`tests_<name>/`, `examples_<name>/`), switched by `COGNITIVE_BUILD_<NAME>_TESTS` / `_EXAMPLES` in `OptionManager` and added in `DevelopmentManager`. Its headers are checked by those tests (`cognitive_add_header_check(... MATCH "^cognitive_name/" EXCLUDE "^cognitive_name/src/")` and `cognitive_add_standalone_check(...)`); the core header check skips them with `EXCLUDE "^cognitive_name/"`.
## Dependency procedure

The same procedure runs for every dependency (`managers/DependencyManager.cmake`):

```text
detect git and package manager
-> search the system                           found: use it
-> TRY_INSTALL on:  package manager            installed: use it
-> FORCE_INSTALL on: git clone + manual build  built: use it
-> still missing: optional = warning, build continues; required = FATAL ERROR
```

| Flag | Meaning |
| --- | --- |
| `COGNITIVE_TRY_INSTALL_<NAME>` / `_ALL` | install with the package manager when not found |
| `COGNITIVE_FORCE_INSTALL_<NAME>` / `_ALL` | clone and build from source when nothing else worked (large libraries warn first: it can take long) |
| `COGNITIVE_<NAME>_ROOT` | use the user's own copy: nothing else is searched or installed |
| `COGNITIVE_DEPENDENCY_DIR` | where installs and builds go (default `libraries/`) |
| `COGNITIVE_VISION_DEPENDENCY_DIR` | the same, for the vision module only |
| `COGNITIVE_WAVE_DEPENDENCY_DIR` | the same, for the wave module only |
| `COGNITIVE_PACKAGE_MANAGER` | `auto` (pacman, pkg, apk, apt, dnf, brew in that order), `none`, or one name |

- Required today: spdlog, Threads; ffmpeg only when `COGNITIVE_USE_VISION` is ON. sndfile is required only when `COGNITIVE_USE_WAVE` is ON. stb_image is required by the vision module and created automatically in `<dependency dir>`.
- Package managers never install system wide and never use root: the packages are only downloaded and unpacked into `<dependency dir>/<manager>-root` (pacman, apt, apk, dnf; `pkg` on Termux uses the apt way). A manager that cannot do this (brew, `pkg` on FreeBSD) is skipped with a warning and the build goes on to git. A copy already on the system is still used when found (step 'search the system').
- Large libraries (ffmpeg, BLAS, LAPACK, oneDNN) can be built from git too, but a warning says it can take a long time. OpenBLAS (BLAS and LAPACK share one build) and ffmpeg are built into `<dependency dir>/install`.
- Logs of every download, configure, build and install step are in `<dependency dir>/logs/`.
- A copy found in `<dependency dir>` on a later run is reused; nothing is rebuilt.

## Generated headers

`<cognitive/version.hpp>` and `<cognitive/config.hpp>` do not exist in the source tree. They are generated into `<build>/generated/` from `templates/` and reach consumers through the `cognitive` target. The version number is defined once, in `project(cognitive VERSION ...)`.
Because of that, the headers can no longer be used without CMake (or without generating them by hand).

Generate another header with `cognitive_generate_header()` (`utils/GenerateHeader.cmake`).

## Install and package

`managers/InstallManager.cmake` runs after the modules, so it sees every target that was created. When `COGNITIVE_INSTALL` is ON it installs:

- the headers of the core and of each enabled module, including the generated ones (`src/` is left out);
- the compiled module libraries;
- `cognitiveConfig.cmake`, the version file and the exported targets (`cognitive::cognitive`, `::learn`, `::vision`, `::wave`), in `<prefix>/<libdir>/cmake/cognitive/`.

The package finds or recreates every dependency the targets link to. Versions are compatible within the same major version.

Two things are not automatic when you extend the library:

- **A new module** must be added to the module list (`foreach(_module learn vision wave)`) in `InstallManager.cmake`.
- **A new dependency** found with `find_package()` needs its own branch in `_cognitive_package_dependency()`. Without one, its target is recreated from its include directories, link libraries and link options only, which suits targets made by cognitive's own find functions.

## Logging

Messages are `[COG-<CATEGORY>-<CODE>] text`. The severity is in `log/LogCodes.cmake`, the text in `log/LogMessages.cmake`:

```cmake
cognitive_log(INFO BACKEND 002 "backend=BLAS")
```

To add a message, add one line to each file (the pair is checked when logging starts). `INFO` messages are printed only with `-DCOGNITIVE_VERBOSE=ON` (the default for top-level builds); warnings and errors always are.
Pass values as one quoted `"key=value"` argument; values must not contain `;`.

## Tests and developer tools

`utils/Testing.cmake`: `cognitive_add_test()`, `cognitive_add_header_check()` and `cognitive_add_standalone_check()`, shared with the modules.
`utils/Toolchain.cmake`: `cognitive_add_dev_flags()` (warnings, sanitizer) and the top-level compiler defaults.
To add a test, create `tests/test_<name>.cpp` and add `<name>` to the list in `tests/CMakeLists.txt`.
