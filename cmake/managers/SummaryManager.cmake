# ==============================================================================
# @file SummaryManager.cmake
# @brief Prints what this configuration decided (lines come from cognitive_summary_add()).
# ==============================================================================

include_guard(GLOBAL)

function(cognitive_print_summary)
    if(NOT COGNITIVE_IS_TOP_LEVEL AND NOT COGNITIVE_VERBOSE)
        return()
    endif()

    set(_sanitizer "none")
    if(COGNITIVE_SANITIZER)
        set(_sanitizer "${COGNITIVE_SANITIZER}")
    endif()
    cognitive_summary_add(options "tests=${COGNITIVE_BUILD_TESTS} examples=${COGNITIVE_BUILD_EXAMPLES} playground=${COGNITIVE_BUILD_PLAYGROUND} sanitizer=${_sanitizer}")
    if(COGNITIVE_USE_VISION)
        cognitive_summary_add(options "vision-tests=${COGNITIVE_BUILD_VISION_TESTS} vision-examples=${COGNITIVE_BUILD_VISION_EXAMPLES}")
    endif()
    if(COGNITIVE_USE_LEARN)
        cognitive_summary_add(options "learn-tests=${COGNITIVE_BUILD_LEARN_TESTS}")
    endif()
    if(COGNITIVE_USE_WAVE)
        cognitive_summary_add(options "wave-tests=${COGNITIVE_BUILD_WAVE_TESTS} wave-examples=${COGNITIVE_BUILD_WAVE_EXAMPLES}")
    endif()
    cognitive_summary_add(deps-dir "${COGNITIVE_DEPENDENCY_DIR}")

    message(STATUS "cognitive configuration")
    message(STATUS "  C++ standard : 20")

    set(_previous "")
    get_property(_lines GLOBAL PROPERTY COGNITIVE_SUMMARY)
    foreach(_line IN LISTS _lines)
        if(NOT _line MATCHES "^([^=]+)=(.*)$")
            continue()
        endif()
        set(_label "${CMAKE_MATCH_1}")
        set(_text "${CMAKE_MATCH_2}")
        if(_label STREQUAL _previous)
            set(_shown "")
        else()
            set(_shown "${_label}")
        endif()
        set(_previous "${_label}")
        string(SUBSTRING "${_shown}                " 0 13 _padded)
        message(STATUS "  ${_padded}: ${_text}")
    endforeach()
endfunction()
