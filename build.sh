#!/usr/bin/env bash
# ==============================================================================
# build.sh - Build helper script for the Cognitive tensor library
#
# This script is a thin wrapper around CMake. It does the following:
#   1. Parses user-friendly command-line options (build type, generator,
#      dependencies, targets).
#   2. Validates the requested dependencies against the supported list.
#   3. Translates the options into the matching CMake definitions, e.g.
#        --use-dependency blas   -> -DCOGNITIVE_USE_BLAS=ON
#        --try-install eigen     -> -DCOGNITIVE_TRY_INSTALL_EIGEN=ON
#        --force-install spdlog  -> -DCOGNITIVE_FORCE_INSTALL_SPDLOG=ON
#        --dependency-root ffmpeg=/opt/ffmpeg -> -DCOGNITIVE_FFMPEG_ROOT=/opt/ffmpeg
#   4. Configures the project with CMake into a per-configuration build
#      directory (build/Release or build/Debug).
#   5. Builds the project (all targets, or only the ones requested).
#      With --target none, step 5 is skipped (configure only).
#
# Run "./build.sh --help" for the full list of options.
# ==============================================================================

set -euo pipefail

# ==========================================
# Default Configuration
# ==========================================

# Build configuration passed to CMake (Release unless --debug is given).
BUILD_TYPE="Release"

# Output directory for CMake files and build artifacts (computed later).
BUILD_DIR=""

# CMake generator, e.g. "Ninja" or "Unix Makefiles".
# Empty means "let CMake pick its default generator".
GENERATOR=""

# Lists filled by the argument parser (comma-separated input is split into arrays).
TRY_INSTALL=()       # dependencies to install with the package manager if not found
FORCE_INSTALL=()     # dependencies to clone and build from source if nothing else worked
DEPENDENCY_ROOT=()   # name=path: a copy of a dependency the user provides
DEPENDENCY_DIR=""    # where installs and builds go (empty = CMake default)
USE_DEPENDENCY=()    # dependencies / modules to enable in the build
TARGETS=()           # specific build targets (empty = build everything)
CONFIGURE_ONLY=0     # 1 = configure only, skip the build step (--target none)
SANITIZER=()         # sanitizers to enable (empty = none)
INSTALL=0            # 1 = build the library only, then install it
PREFIX=""            # install prefix (empty = CMake default)

# Prefixes of the CMake definitions used by Cognitive.
USE_PREFIX="COGNITIVE_USE"
TRY_PREFIX="COGNITIVE_TRY_INSTALL"
FORCE_PREFIX="COGNITIVE_FORCE_INSTALL"

# Whitelists used to validate user input.
SUPPORTED_USE=(blas lapack eigen onednn opencl vision learn wave)
# Large libraries (blas, lapack, onednn, ffmpeg) can be built from source too, but it takes long.
SUPPORTED_INSTALL=(all spdlog stb_image eigen blas lapack onednn ffmpeg sndfile)
SUPPORTED_FORCE=(all spdlog stb_image eigen blas lapack onednn ffmpeg sndfile)
SUPPORTED_ROOT=(spdlog stb_image eigen blas lapack onednn ffmpeg sndfile)
SUPPORTED_SANITIZER=(address thread undefined)

# ==========================================
# Help Message
# ==========================================

# Prints usage information for every supported option.
show_help() {
    cat <<'EOF'
Build Configuration Script (Cognitive)
======================================

USAGE:
    ./build.sh [OPTIONS]

BUILD TYPE:
    --release
        Build using Release configuration (default).

    --debug
        Build using Debug configuration.

GENERATOR:
    --generator <name>
        Specify the CMake generator.
        Examples: --generator Ninja
                  --generator "Unix Makefiles"

DEPENDENCY INSTALLATION:
    Order for every dependency: system -> package manager (--try-install)
    -> git clone and build (--force-install). A required dependency that is
    still missing is a fatal error, an optional one a warning.

    --try-install <dependency1,dependency2,...>
        Install missing dependencies with the package manager
        (packages are unpacked into the dependencies directory:
        nothing is installed system wide and no root is needed).
        Supported: all, spdlog, stb_image, eigen, blas, lapack, onednn, ffmpeg, sndfile

        Examples:
            --try-install all
            --try-install blas,eigen

    --force-install <dependency1,dependency2,...>
        Clone and build missing dependencies from source (last resort).
        Large libraries (blas, lapack, onednn, ffmpeg) are built too, with a
        warning first: this can take a long time (logs in the dependencies directory).
        Supported: all, spdlog, stb_image, eigen, blas, lapack, onednn, ffmpeg, sndfile

    --dependency-root <name=path[,name=path...]>
        Use your own copy of a dependency. Nothing is searched or installed for it.
        Example: --dependency-root ffmpeg=/opt/ffmpeg

    --dependency-dir <path>
        Where installs and builds go (default: libraries/).

DEPENDENCY SELECTION:
    --use-dependency <dependency1,dependency2,...>
        Enable dependencies / modules in the build.
        Supported: blas, lapack, eigen, onednn, opencl, vision, learn, wave

        Examples:
            --use-dependency blas,lapack
            --use-dependency blas,eigen,vision
            --use-dependency opencl
            --use-dependency learn,vision

BUILD TARGETS:
    --target <target1,target2,...>
        Build only the specified targets.
        Examples: --target test
                  --target test,benchmark

    --target none
        Configure only: generate the build files but do not build.
        Must be the only value given to --target.
        Example: ./build.sh --use-dependency learn,vision --target none

INSTALL:
    --install
        Build the library (without tests, examples, playground) and install it.
        Uses its own build directory (build/<type>-install). See docs/INSTALL.md.

    --prefix <path>
        Where --install puts the files (default: CMake's, usually /usr/local).
        Example: ./build.sh --install --prefix "$HOME/.local"

GENERAL OPTIONS:
    --help
        Display this help message and exit.

EXAMPLES:
    ./build.sh --release
    ./build.sh --debug --generator Ninja
    ./build.sh --try-install blas,eigen
    ./build.sh --force-install spdlog
    ./build.sh --use-dependency blas,lapack --target test
    ./build.sh --use-dependency learn,vision --target none

    ./build.sh \
        --release \
        --generator Ninja \
        --try-install all \
        --force-install spdlog,stb_image \
        --use-dependency blas,lapack,eigen,onednn,vision,learn \
        --target test,benchmark

SANITIZER:
    --sanitizer <name1,name2>
        Enable sanitizers for tests and examples. address and thread cannot be combined.
        Supported: address, thread, undefined
        Example: --sanitizer address,undefined
EOF
}

# ==========================================
# Helpers
# ==========================================

# Converts a string to upper case (e.g. "blas" -> "BLAS").
# Used to build CMake definition names from user input.
to_upper() {
    echo "$1" | tr '[:lower:]' '[:upper:]'
}

# Returns success (0) if the first argument is found in the remaining arguments.
# Usage: contains "blas" "${SUPPORTED_USE[@]}"
contains() {
    local needle="$1"; shift
    local item
    for item in "$@"; do
        [[ "$item" == "$needle" ]] && return 0
    done
    return 1
}

# Ensures an option that expects a value actually received one.
# Called as: require_value "$@"  ($1 = option name, $2 = its value)
require_value() {
    if [[ $# -lt 2 || -z "${2:-}" || "$2" == --* ]]; then
        echo "Error: $1 requires a value."
        exit 1
    fi
}

# ==========================================
# Argument Parser
# ==========================================

# Walks through every command-line argument and stores the result in the
# configuration variables defined above. Unknown options abort the script.
while [[ $# -gt 0 ]]; do
    case "$1" in
        --release)
            BUILD_TYPE="Release"
            shift
            ;;

        --debug)
            BUILD_TYPE="Debug"
            shift
            ;;

        --generator)
            require_value "$@"
            GENERATOR="$2"
            shift 2
            ;;

        --try-install)
            require_value "$@"
            # Split "a,b,c" into the array (a b c).
            IFS=',' read -ra TRY_INSTALL <<< "$2"
            shift 2
            ;;

        --use-dependency)
            require_value "$@"
            IFS=',' read -ra USE_DEPENDENCY <<< "$2"
            shift 2
            ;;

        --target)
            require_value "$@"
            IFS=',' read -ra TARGETS <<< "$2"
            # "--target none" means: configure only, do not build.
            if [[ ${#TARGETS[@]} -eq 1 && "${TARGETS[0]}" == "none" ]]; then
                TARGETS=()
                CONFIGURE_ONLY=1
            fi
            shift 2
            ;;

        --force-install)
            require_value "$@"
            IFS=',' read -ra FORCE_INSTALL <<< "$2"
            shift 2
            ;;

        --dependency-root)
            require_value "$@"
            IFS=',' read -ra DEPENDENCY_ROOT <<< "$2"
            shift 2
            ;;

        --dependency-dir)
            require_value "$@"
            DEPENDENCY_DIR="$2"
            shift 2
            ;;
            
        --sanitizer)
            require_value "$@"
            IFS=',' read -ra SANITIZER <<< "$2"
            shift 2
            ;;
            
        --install)
            INSTALL=1
            shift
            ;;

        --prefix)
            require_value "$@"
            PREFIX="$2"
            shift 2
            ;;

        --help)
            show_help
            exit 0
            ;;

        *)
            echo "Unknown argument: $1"
            echo "Use --help to see available options."
            exit 1
            ;;
    esac
done

# ==========================================
# Validation
# ==========================================

# Reject any dependency that is not in the supported lists, so typos fail
# early instead of being silently ignored by CMake.
# (The "${arr[@]+...}" form keeps empty arrays safe under "set -u".)
for dep in "${USE_DEPENDENCY[@]+"${USE_DEPENDENCY[@]}"}"; do
    if ! contains "$dep" "${SUPPORTED_USE[@]}"; then
        echo "Error: unsupported dependency for --use-dependency: $dep"
        echo "Supported: ${SUPPORTED_USE[*]}"
        exit 1
    fi
done

for dep in "${TRY_INSTALL[@]+"${TRY_INSTALL[@]}"}"; do
    if ! contains "$dep" "${SUPPORTED_INSTALL[@]}"; then
        echo "Error: unsupported dependency for --try-install: $dep"
        echo "Supported: ${SUPPORTED_INSTALL[*]}"
        exit 1
    fi
done

for dep in "${FORCE_INSTALL[@]+"${FORCE_INSTALL[@]}"}"; do
    if ! contains "$dep" "${SUPPORTED_FORCE[@]}"; then
        echo "Error: unsupported dependency for --force-install: $dep"
        echo "Supported: ${SUPPORTED_FORCE[*]}"
        exit 1
    fi
done

for entry in "${DEPENDENCY_ROOT[@]+"${DEPENDENCY_ROOT[@]}"}"; do
    if [[ "$entry" != *=* || -z "${entry%%=*}" || -z "${entry#*=}" ]]; then
        echo "Error: --dependency-root expects name=path, got: $entry"
        exit 1
    fi
    if ! contains "${entry%%=*}" "${SUPPORTED_ROOT[@]}"; then
        echo "Error: unsupported dependency for --dependency-root: ${entry%%=*}"
        echo "Supported: ${SUPPORTED_ROOT[*]}"
        exit 1
    fi
done

for san in "${SANITIZER[@]+"${SANITIZER[@]}"}"; do
    if ! contains "$san" "${SUPPORTED_SANITIZER[@]}"; then
        echo "Error: unsupported sanitizer for --sanitizer: $san"
        echo "Supported: ${SUPPORTED_SANITIZER[*]}"
        exit 1
    fi
done

# ==========================================
# Compose CMake Arguments
# ==========================================

# The script directory is treated as the project root, and each build type
# gets its own folder (build/Release, build/Debug) so they never mix.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SANITIZER_LIST=""
SANITIZER_SUFFIX=""
if [[ ${#SANITIZER[@]} -gt 0 ]]; then
    SANITIZER_LIST="$(IFS=,; echo "${SANITIZER[*]}")"
    SANITIZER_SUFFIX="-${SANITIZER_LIST//,/+}"
fi
BUILD_DIR="${SCRIPT_DIR}/build/${BUILD_TYPE}${SANITIZER_SUFFIX}"

if [[ "$INSTALL" -eq 1 ]]; then
    if [[ "$CONFIGURE_ONLY" -eq 1 || ${#TARGETS[@]} -gt 0 || -n "$SANITIZER_LIST" ]]; then
        echo "Error: --install cannot be combined with --target or --sanitizer."
        exit 1
    fi
    BUILD_DIR="${BUILD_DIR}-install"
elif [[ -n "$PREFIX" ]]; then
    echo "Error: --prefix needs --install."
    exit 1
fi

# Base arguments: source dir, build dir, and build type.
CMAKE_ARGS=(
    -S "$SCRIPT_DIR"
    -B "$BUILD_DIR"
    -DCMAKE_BUILD_TYPE="$BUILD_TYPE"
)

if [[ "$INSTALL" -eq 1 ]]; then
    CMAKE_ARGS+=(-DCOGNITIVE_INSTALL=ON)
    for part in TESTS EXAMPLES PLAYGROUND VISION_TESTS VISION_EXAMPLES LEARN_TESTS WAVE_TESTS WAVE_EXAMPLES; do
        CMAKE_ARGS+=("-DCOGNITIVE_BUILD_${part}=OFF")
    done
    if [[ -n "$PREFIX" ]]; then
        CMAKE_ARGS+=("-DCMAKE_INSTALL_PREFIX=$PREFIX")
    fi
fi

# Only pass -G when the user picked a generator.
if [[ -n "$GENERATOR" ]]; then
    CMAKE_ARGS+=(-G "$GENERATOR")
fi

# --use-dependency -> -DCOGNITIVE_USE_<NAME>=ON
# Enables BLAS, LAPACK, Eigen, oneDNN, OpenCL, or the Vision, Learn or Wave module.
for dep in "${USE_DEPENDENCY[@]+"${USE_DEPENDENCY[@]}"}"; do
    CMAKE_ARGS+=("-D${USE_PREFIX}_$(to_upper "$dep")=ON")
done

# --try-install -> -DCOGNITIVE_TRY_INSTALL_<NAME>=ON ("all" -> ..._ALL)
# Install the dependency with the package manager when it cannot be found.
for dep in "${TRY_INSTALL[@]+"${TRY_INSTALL[@]}"}"; do
    CMAKE_ARGS+=("-D${TRY_PREFIX}_$(to_upper "$dep")=ON")
done

# --force-install -> -DCOGNITIVE_FORCE_INSTALL_<NAME>=ON ("all" -> ..._ALL)
# Clone and build the dependency from source when nothing else worked.
for dep in "${FORCE_INSTALL[@]+"${FORCE_INSTALL[@]}"}"; do
    CMAKE_ARGS+=("-D${FORCE_PREFIX}_$(to_upper "$dep")=ON")
done

# --dependency-root name=path -> -DCOGNITIVE_<NAME>_ROOT=path
for entry in "${DEPENDENCY_ROOT[@]+"${DEPENDENCY_ROOT[@]}"}"; do
    CMAKE_ARGS+=("-DCOGNITIVE_$(to_upper "${entry%%=*}")_ROOT=${entry#*=}")
done

if [[ -n "$SANITIZER_LIST" ]]; then
    CMAKE_ARGS+=("-DCOGNITIVE_SANITIZER=${SANITIZER_LIST}")
fi

# --dependency-dir -> -DCOGNITIVE_DEPENDENCY_DIR=path
if [[ -n "$DEPENDENCY_DIR" ]]; then
    CMAKE_ARGS+=("-DCOGNITIVE_DEPENDENCY_DIR=$DEPENDENCY_DIR")
fi

# ==========================================
# Configure
# ==========================================

# Print a summary of the chosen configuration before running CMake.
echo "==> Build type : $BUILD_TYPE"
echo "==> Build dir  : $BUILD_DIR"
echo "==> Generator  : ${GENERATOR:-default}"
echo "==> Use        : ${USE_DEPENDENCY[*]:-none}"
echo "==> Try install: ${TRY_INSTALL[*]:-none}"
echo "==> Force install: ${FORCE_INSTALL[*]:-none}"
if [[ "$CONFIGURE_ONLY" -eq 1 ]]; then
    echo "==> Targets    : none (configure only)"
else
    echo "==> Targets    : ${TARGETS[*]:-all}"
fi
echo

# Generate the build system (configure step).
cmake "${CMAKE_ARGS[@]}"

# ==========================================
# Build
# ==========================================

# --target none: stop after configure.
if [[ "$CONFIGURE_ONLY" -eq 1 ]]; then
    echo
    echo "==> Configure finished (build skipped): $BUILD_DIR"
    exit 0
fi

# Compile using all available cores; build only selected targets if given.
BUILD_ARGS=(--build "$BUILD_DIR" --config "$BUILD_TYPE" --parallel)

if [[ ${#TARGETS[@]} -gt 0 ]]; then
    BUILD_ARGS+=(--target "${TARGETS[@]}")
fi

cmake "${BUILD_ARGS[@]}"

echo
echo "==> Build finished: $BUILD_DIR"

if [[ "$INSTALL" -eq 1 ]]; then
    cmake --install "$BUILD_DIR" --config "$BUILD_TYPE"
fi
