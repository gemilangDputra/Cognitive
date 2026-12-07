# ==============================================================================
# vision module: images and video. Optional; the core library never needs it.
#
#   -DCOGNITIVE_USE_VISION=ON
#
# The module looks after its own conditions:
#   ffmpeg     required   (libraries, plus the ffmpeg program when there is one)
#   stb_image  required   (created automatically inside the dependencies directory)
# Where the module's dependencies go can be set apart from the core:
#   -DCOGNITIVE_VISION_DEPENDENCY_DIR=<dir>   (default: COGNITIVE_DEPENDENCY_DIR)
#
# What it builds is the library cognitive_vision (alias cognitive::vision).
# The module is the directory include/cognitive_vision/. If its CMakeLists.txt
# exists it is added and can read COGNITIVE_VISION_LINK_TARGETS; otherwise an
# INTERFACE target carries the dependencies. The generated
# <cognitive_vision/config.hpp> says what was found.
# ==============================================================================

option(COGNITIVE_USE_VISION "Build the vision module (images and video)" OFF)
set(COGNITIVE_VISION_DEPENDENCY_DIR "" CACHE PATH
    "Where the vision module puts its dependencies (empty = COGNITIVE_DEPENDENCY_DIR)")

function(cognitive_module_vision)
    set(_dir "${COGNITIVE_VISION_DEPENDENCY_DIR}")
    if(NOT _dir)
        set(_dir "${COGNITIVE_DEPENDENCY_DIR}")
    endif()

    cognitive_resolve_dependency(ffmpeg REQUIRED DIR "${_dir}")
    cognitive_resolve_dependency(stb_image REQUIRED DIR "${_dir}")
    cognitive_log(INFO MODULE 005 "module=vision")

    # What cognitive_vision/config.hpp reports.
    set(COGNITIVE_VISION_HAS_FFMPEG FALSE)
    set(COGNITIVE_VISION_HAS_FFMPEG_CLI FALSE)
    set(COGNITIVE_VISION_HAS_STB_IMAGE FALSE)
    set(_links "")

    cognitive_dependency_found(ffmpeg _has_ffmpeg)
    if(_has_ffmpeg)
        set(COGNITIVE_VISION_HAS_FFMPEG TRUE)
        get_property(_cli GLOBAL PROPERTY COGNITIVE_FFMPEG_EXECUTABLE)
        if(_cli)
            set(COGNITIVE_VISION_HAS_FFMPEG_CLI TRUE)
        endif()
        cognitive_dependency_targets(ffmpeg _targets)
        list(APPEND _links ${_targets})
    endif()

    # stb_image is required, so resolving it either worked or stopped the configure.
    set(COGNITIVE_VISION_HAS_STB_IMAGE TRUE)
    cognitive_dependency_targets(stb_image _targets)
    list(APPEND _links ${_targets})

    cognitive_generate_header(TEMPLATE vision.config.hpp.in OUTPUT cognitive_vision/config.hpp CATEGORY CONFIG)

    set(COGNITIVE_VISION_LINK_TARGETS "${_links}")
    set(_source "${PROJECT_SOURCE_DIR}/include/cognitive_vision")
    if(EXISTS "${_source}/CMakeLists.txt")
        add_subdirectory("${_source}" "${PROJECT_BINARY_DIR}/cognitive_vision")
    endif()
    if(NOT TARGET cognitive_vision)
        add_library(cognitive_vision INTERFACE)
        target_link_libraries(cognitive_vision INTERFACE cognitive::cognitive ${_links})
    endif()
    if(NOT TARGET cognitive::vision)
        add_library(cognitive::vision ALIAS cognitive_vision)
    endif()

    cognitive_log(INFO MODULE 007 "module=vision")
endfunction()
