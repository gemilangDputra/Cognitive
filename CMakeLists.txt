cmake_minimum_required(VERSION 3.18)

project(cognitive
    VERSION 1.0.0
    DESCRIPTION "Header-only C++20 tensor library"
    LANGUAGES CXX
)

# The CMake logic lives in cmake/. This file only states the order of the steps.
#
#   cmake/log/            structured logging        cognitive_log()
#   cmake/utils/          shared helpers            Registry, GenerateHeader, Toolchain, Testing
#   cmake/managers/       one manager per concern   cognitive_setup_*()
#   cmake/dependencies/   required libraries        one file each
#   cmake/backends/       optional accelerators     one file each
#   cmake/modules/        optional modules          one file each
#   cmake/templates/      generated headers         *.hpp.in

# ---------------------------------------------------------------------------
# Project context
# ---------------------------------------------------------------------------

if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    set(COGNITIVE_IS_TOP_LEVEL ON)
else()
    set(COGNITIVE_IS_TOP_LEVEL OFF)
endif()

set(COGNITIVE_CMAKE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
list(APPEND CMAKE_MODULE_PATH "${COGNITIVE_CMAKE_DIR}")

include(log/LogManager)
include(managers/OptionManager)
include(managers/DependencyManager)
include(managers/BackendManager)
include(managers/VersionManager)
include(managers/ConfigManager)
include(managers/TargetManager)
include(managers/ModuleManager)
include(managers/DevelopmentManager)
include(managers/SummaryManager)
include(managers/InstallManager)

# Compiler defaults apply to the whole build tree, so they are set here, in
# directory scope, before any target is created.
if(COGNITIVE_IS_TOP_LEVEL)
    cognitive_toolchain_defaults()
endif()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

cognitive_initialize_options()
cognitive_initialize_logging()

# ---------------------------------------------------------------------------
# What the library needs: required dependencies, optional backends
# ---------------------------------------------------------------------------

cognitive_resolve_dependencies()
cognitive_setup_backends()

# ---------------------------------------------------------------------------
# Generated headers and the library target
#   target_link_libraries(my_app PRIVATE cognitive::cognitive)
# ---------------------------------------------------------------------------

cognitive_setup_version()
cognitive_setup_configs()
cognitive_setup_target()

# ---------------------------------------------------------------------------
# Optional modules and developer tooling (both build on the target above)
# ---------------------------------------------------------------------------

if(COGNITIVE_BUILD_TESTS OR COGNITIVE_BUILD_VISION_TESTS OR COGNITIVE_BUILD_LEARN_TESTS
        OR COGNITIVE_BUILD_WAVE_TESTS)
    enable_testing()   # directory-level command: it has no effect when called from a function
endif()

cognitive_setup_modules()
cognitive_setup_install()
cognitive_setup_development()

cognitive_print_summary()
