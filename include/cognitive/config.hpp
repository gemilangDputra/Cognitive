#pragma once

#include <cognitive/version.hpp>

/**
 * @file config.hpp
 * @brief Compile-time configuration: which optional backends are compiled in.
 *
 * Every value here is normally injected by CMake as a compile definition
 * (see the options in the top-level CMakeLists.txt), for example:
 *
 *     cmake -B build -DCOGNITIVE_USE_BLAS=ON -DCOGNITIVE_USE_ONEDNN=ON
 *
 * The fallbacks below only apply when the headers are used without CMake.
 * There is no thread-limit option: the native kernels size themselves from the
 * hardware, and BLAS / oneDNN use their own thread pools (OPENBLAS_NUM_THREADS,
 * OMP_NUM_THREADS, ... as usual).
 */

/// Optional backends. They are 0 unless CMake enabled and found them.
#ifndef COGNITIVE_HAS_BLAS
#define COGNITIVE_HAS_BLAS 0
#endif
#ifndef COGNITIVE_HAS_LAPACK
#define COGNITIVE_HAS_LAPACK 0
#endif
#ifndef COGNITIVE_HAS_EIGEN
#define COGNITIVE_HAS_EIGEN 0
#endif
#ifndef COGNITIVE_HAS_ONEDNN
#define COGNITIVE_HAS_ONEDNN 0
#endif

namespace cognitive::config {
    inline constexpr bool has_blas   = COGNITIVE_HAS_BLAS   != 0;
    inline constexpr bool has_lapack = COGNITIVE_HAS_LAPACK != 0;
    inline constexpr bool has_eigen  = COGNITIVE_HAS_EIGEN  != 0;
    inline constexpr bool has_onednn = COGNITIVE_HAS_ONEDNN != 0;
}
