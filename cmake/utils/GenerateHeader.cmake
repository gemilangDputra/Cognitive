# ==============================================================================
# @file GenerateHeader.cmake
# @brief Turn a template from cmake/templates/ into a header in <build>/generated/.
#
#   cognitive_generate_header(TEMPLATE <file.hpp.in> OUTPUT <path/in/generated.hpp>
#                             [CATEGORY VERSION|CONFIG])
#
# The template is processed with configure_file(@ONLY), so it can use both
# @VARIABLES@ and #cmakedefine01. Variables are read from the caller's scope.
# CATEGORY only picks which log codes are used (default CONFIG).
# ==============================================================================

include_guard(GLOBAL)

function(cognitive_generate_header)
    cmake_parse_arguments(PARSE_ARGV 0 _g "" "TEMPLATE;OUTPUT;CATEGORY" "")

    if(NOT _g_CATEGORY)
        set(_g_CATEGORY CONFIG)
    endif()
    if(_g_CATEGORY STREQUAL "VERSION")
        set(_start 003)
        set(_done 004)
        set(_missing 007)
        set(_failed 008)
    else()
        set(_start 001)
        set(_done 002)
        set(_missing 003)
        set(_failed 004)
    endif()

    set(_template "${COGNITIVE_CMAKE_DIR}/templates/${_g_TEMPLATE}")
    set(_output "${PROJECT_BINARY_DIR}/generated/${_g_OUTPUT}")

    if(NOT EXISTS "${_template}")
        cognitive_log(FATAL_ERROR ${_g_CATEGORY} ${_missing} "path=${_template}")
        return()
    endif()

    cognitive_log(INFO ${_g_CATEGORY} ${_start} "output=${_output}")
    configure_file("${_template}" "${_output}" @ONLY)

    if(NOT EXISTS "${_output}")
        cognitive_log(FATAL_ERROR ${_g_CATEGORY} ${_failed} "reason=configure_file wrote nothing")
        return()
    endif()
    cognitive_log(INFO ${_g_CATEGORY} ${_done} "output=${_output}")
endfunction()
