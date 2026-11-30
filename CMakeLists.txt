cmake_minimum_required(VERSION 3.18)

project(cognitive
    VERSION 0.5.0
    DESCRIPTION "Header-only C++20 tensor library"
    LANGUAGES CXX
)

# ---------------------------------------------------------------------------
# Is this the top-level project, or was it added with add_subdirectory()/
# FetchContent? Tests, examples and dev flags are only built at top level.
# ---------------------------------------------------------------------------
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(COGNITIVE_IS_TOP_LEVEL ON)
else()
    set(COGNITIVE_IS_TOP_LEVEL OFF)
endif()

if(COGNITIVE_IS_TOP_LEVEL)
    if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
        set(CMAKE_BUILD_TYPE Debug CACHE STRING "Build type" FORCE)
    endif()
    set(CMAKE_CXX_EXTENSIONS OFF)
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
endif()

# ---------------------------------------------------------------------------
# User options (pass with -D on the command line)
# ---------------------------------------------------------------------------
option(COGNITIVE_BUILD_TESTS    "Build the test suite"  ${COGNITIVE_IS_TOP_LEVEL})
option(COGNITIVE_BUILD_EXAMPLES "Build the examples"    ${COGNITIVE_IS_TOP_LEVEL})
option(COGNITIVE_BUILD_PLAYGROUND
    "Build the development playground"
    ${COGNITIVE_IS_TOP_LEVEL}
)

set(COGNITIVE_SANITIZER "" CACHE STRING
    "Sanitizer for tests/examples: address | thread | undefined (empty = none)")
set_property(CACHE COGNITIVE_SANITIZER PROPERTY STRINGS "" address thread undefined)

# Optional backends. Nothing is required by default.
option(COGNITIVE_USE_BLAS   "Link a BLAS implementation (see BLA_VENDOR)"   OFF)
option(COGNITIVE_USE_LAPACK "Link LAPACK (implies BLAS; see BLA_VENDOR)"    OFF)
option(COGNITIVE_USE_EIGEN  "Link Eigen3"                                   OFF)
option(COGNITIVE_USE_ONEDNN "Link oneDNN"                                   OFF)

# spdlog is required (error / warning / info messages). It is looked up with
# find_package first; if it is not installed it is downloaded at configure time.
option(COGNITIVE_FETCH_SPDLOG "Download spdlog when find_package cannot find it" ON)
set(COGNITIVE_SPDLOG_VERSION "1.14.1" CACHE STRING "spdlog version to download")

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(CognitiveBackends)   # sets COGNITIVE_BACKEND_LIBRARIES / _DEFINITIONS

# ---------------------------------------------------------------------------
# The library itself: header-only, so an INTERFACE target.
#   target_link_libraries(my_app PRIVATE cognitive::cognitive)
# ---------------------------------------------------------------------------
find_package(Threads REQUIRED)   # std::shared_mutex / std::thread need pthreads

# --- spdlog ---------------------------------------------------------------
find_package(spdlog CONFIG QUIET)
if(NOT TARGET spdlog::spdlog AND NOT TARGET spdlog::spdlog_header_only)
    if(NOT COGNITIVE_FETCH_SPDLOG)
        message(FATAL_ERROR
            "cognitive needs spdlog. Install it (libspdlog-dev, vcpkg, conan, ...), "
            "point CMAKE_PREFIX_PATH at it, or enable -DCOGNITIVE_FETCH_SPDLOG=ON.")
    endif()
    include(FetchContent)
    set(SPDLOG_BUILD_EXAMPLE OFF CACHE BOOL "" FORCE)
    set(SPDLOG_BUILD_TESTS   OFF CACHE BOOL "" FORCE)
    set(SPDLOG_INSTALL       OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(spdlog
        URL https://github.com/gabime/spdlog/archive/refs/tags/v${COGNITIVE_SPDLOG_VERSION}.tar.gz)
    FetchContent_MakeAvailable(spdlog)
endif()
# Header-only flavour: nothing extra to build or link.
if(TARGET spdlog::spdlog_header_only)
    set(COGNITIVE_SPDLOG_TARGET spdlog::spdlog_header_only)
else()
    set(COGNITIVE_SPDLOG_TARGET spdlog::spdlog)
endif()

add_library(cognitive INTERFACE)
add_library(cognitive::cognitive ALIAS cognitive)

target_compile_features(cognitive INTERFACE cxx_std_20)

target_include_directories(cognitive
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_link_libraries(cognitive
    INTERFACE
        Threads::Threads
        ${COGNITIVE_SPDLOG_TARGET}
        ${COGNITIVE_BACKEND_LIBRARIES}
)

# These become the macros read by <cognitive/config.hpp>.
target_compile_definitions(cognitive
    INTERFACE
        COGNITIVE_CMAKE_VERSION="${PROJECT_VERSION}"
        ${COGNITIVE_BACKEND_DEFINITIONS}
)

# ---------------------------------------------------------------------------
# Warnings + sanitizer flags for our own tests/examples (not exported).
# ---------------------------------------------------------------------------
add_library(cognitive_dev_flags INTERFACE)

if(MSVC)
    target_compile_options(cognitive_dev_flags INTERFACE /W4)
else()
    target_compile_options(cognitive_dev_flags INTERFACE -Wall -Wextra -Wpedantic)
endif()

if(COGNITIVE_SANITIZER)
    if(NOT COGNITIVE_SANITIZER MATCHES "^(address|thread|undefined)$")
        message(FATAL_ERROR
            "COGNITIVE_SANITIZER must be address, thread or undefined "
            "(got '${COGNITIVE_SANITIZER}')")
    endif()
    target_compile_options(cognitive_dev_flags INTERFACE
        -fsanitize=${COGNITIVE_SANITIZER} -fno-omit-frame-pointer)
    target_link_options(cognitive_dev_flags INTERFACE
        -fsanitize=${COGNITIVE_SANITIZER})
endif()

# ---------------------------------------------------------------------------
# Examples and tests
# ---------------------------------------------------------------------------
if(COGNITIVE_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

if(COGNITIVE_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

if(COGNITIVE_BUILD_PLAYGROUND)
    add_subdirectory(playground)
endif()

# ---------------------------------------------------------------------------
# Configuration summary
# ---------------------------------------------------------------------------
if(COGNITIVE_IS_TOP_LEVEL)
    message(STATUS "cognitive ${PROJECT_VERSION}")
    message(STATUS "  C++ standard : 20")
    message(STATUS "  BLAS / LAPACK: ${COGNITIVE_USE_BLAS} / ${COGNITIVE_USE_LAPACK}")
    message(STATUS "  Eigen / oneDNN: ${COGNITIVE_USE_EIGEN} / ${COGNITIVE_USE_ONEDNN}")
    message(STATUS "  spdlog       : ${COGNITIVE_SPDLOG_TARGET}")
    message(STATUS "  sanitizer    : '${COGNITIVE_SANITIZER}'")
endif()
