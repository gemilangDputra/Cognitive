#!/usr/bin/env bash
# Builds (Release, its own directory) and runs the CPU / OpenCL benchmark of cognitive_vision.
#   examples_vision/benchmark_opencl.sh [--size WxH]... [--repeat N] [--filter TEXT] [--csv]
# BUILD_DIR changes the build directory (default: <project>/build/benchmark-opencl).
# JOBS changes the number of parallel compile jobs (default: the number of processors).
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
build="${BUILD_DIR:-$root/build/benchmark-opencl}"
cmake -S "$root" -B "$build" -DCMAKE_BUILD_TYPE=Release -DCOGNITIVE_USE_OPENCL=ON -DCOGNITIVE_USE_VISION=ON \
      -DCOGNITIVE_BUILD_VISION_EXAMPLES=ON >&2
cmake --build "$build" --target cognitive_vision_benchmark_opencl --parallel "${JOBS:-$(nproc)}" >&2
exec "$(find "$build" -name cognitive_vision_benchmark_opencl -type f | head -1)" "$@"
