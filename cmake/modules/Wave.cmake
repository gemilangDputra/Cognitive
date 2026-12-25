# ==============================================================================
# wave module: signals and audio files. Optional; the core library never needs it.
#
#   -DCOGNITIVE_USE_WAVE=ON
#
# The module looks after its own conditions:
#   libsndfile  required
# Where the module's dependencies go can be set apart from the core:
#   -DCOGNITIVE_WAVE_DEPENDENCY_DIR=<dir>   (default: COGNITIVE_DEPENDENCY_DIR)
#
# What it builds is the library cognitive_wave (alias cognitive::wave), from
# include/cognitive_wave/.
# ==============================================================================

option(COGNITIVE_USE_WAVE "Build the wave module (signals and audio files)" OFF)
set(COGNITIVE_WAVE_DEPENDENCY_DIR "" CACHE PATH
    "Where the wave module puts its dependencies (empty = COGNITIVE_DEPENDENCY_DIR)")

function(cognitive_module_wave)
    set(_dir "${COGNITIVE_WAVE_DEPENDENCY_DIR}")
    if(NOT _dir)
        set(_dir "${COGNITIVE_DEPENDENCY_DIR}")
    endif()

    cognitive_resolve_dependency(sndfile REQUIRED DIR "${_dir}")
    cognitive_log(INFO MODULE 005 "module=wave")
    cognitive_dependency_targets(sndfile COGNITIVE_WAVE_LINK_TARGETS)

    add_subdirectory("${PROJECT_SOURCE_DIR}/include/cognitive_wave" "${PROJECT_BINARY_DIR}/cognitive_wave")

    cognitive_log(INFO MODULE 007 "module=wave")
endfunction()
