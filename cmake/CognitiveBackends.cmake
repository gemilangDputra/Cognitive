# Optional numeric backends.
#
# Each backend is OFF by default and only looked up when the user turns it on:
#
#   cmake -B build -DCOGNITIVE_USE_BLAS=ON -DBLA_VENDOR=OpenBLAS
#   cmake -B build -DCOGNITIVE_USE_LAPACK=ON -DBLA_VENDOR=Intel10_64lp
#
# BLAS and LAPACK are *interfaces*; many libraries implement them (OpenBLAS,
# Intel MKL, ATLAS, Apple Accelerate, FlexiBLAS, reference BLAS ...). CMake's
# standard FindBLAS / FindLAPACK modules pick the implementation, controlled by:
#
#   BLA_VENDOR      Which implementation to look for, e.g. OpenBLAS,
#                   Intel10_64lp (MKL, 32-bit ints, sequential or threaded),
#                   Intel10_64ilp (MKL, 64-bit ints), Apple, FlexiBLAS,
#                   ATLAS, Generic. Unset = try everything.
#   BLA_STATIC      ON to prefer static libraries.
#   BLAS_LIBRARIES / LAPACK_LIBRARIES
#                   Set these yourself to bypass the search entirely and use
#                   an exact library, e.g.
#                   -DBLAS_LIBRARIES=/opt/openblas/lib/libopenblas.so
#
# This file sets two variables for the top-level CMakeLists.txt:
#   COGNITIVE_BACKEND_LIBRARIES    imported targets to link
#   COGNITIVE_BACKEND_DEFINITIONS  COGNITIVE_HAS_* macros read by config.hpp

set(COGNITIVE_BACKEND_LIBRARIES "")
set(COGNITIVE_BACKEND_DEFINITIONS "")

# --- BLAS / LAPACK ---------------------------------------------------------
# LAPACK sits on top of BLAS, so asking for LAPACK also provides BLAS.
if(COGNITIVE_USE_LAPACK)
    find_package(LAPACK REQUIRED)            # also locates BLAS
    list(APPEND COGNITIVE_BACKEND_LIBRARIES LAPACK::LAPACK)
    list(APPEND COGNITIVE_BACKEND_DEFINITIONS COGNITIVE_HAS_LAPACK=1 COGNITIVE_HAS_BLAS=1)
    message(STATUS "cognitive: LAPACK ${LAPACK_LIBRARIES}")
    message(STATUS "cognitive: BLAS   ${BLAS_LIBRARIES}")
elseif(COGNITIVE_USE_BLAS)
    find_package(BLAS REQUIRED)
    list(APPEND COGNITIVE_BACKEND_LIBRARIES BLAS::BLAS)
    list(APPEND COGNITIVE_BACKEND_DEFINITIONS COGNITIVE_HAS_BLAS=1)
    message(STATUS "cognitive: BLAS ${BLAS_LIBRARIES}")
endif()

# --- Eigen -----------------------------------------------------------------
if(COGNITIVE_USE_EIGEN)
    find_package(Eigen3 3.3 REQUIRED NO_MODULE)
    list(APPEND COGNITIVE_BACKEND_LIBRARIES Eigen3::Eigen)
    list(APPEND COGNITIVE_BACKEND_DEFINITIONS COGNITIVE_HAS_EIGEN=1)
endif()

# --- oneDNN ----------------------------------------------------------------
if(COGNITIVE_USE_ONEDNN)
    find_package(dnnl REQUIRED)               # provides DNNL::dnnl
    list(APPEND COGNITIVE_BACKEND_LIBRARIES DNNL::dnnl)
    list(APPEND COGNITIVE_BACKEND_DEFINITIONS COGNITIVE_HAS_ONEDNN=1)
endif()
