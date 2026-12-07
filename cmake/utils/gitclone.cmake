# ==============================================================================
# @file gitclone.cmake
# @brief Shallow `git clone` used by the dependency manager (last provider).
#
#   cognitive_git_clone(DEPENDENCY <name> URL <url> [TAG <tag-or-branch>]
#                       DEST <dir> LOG <logfile> RESULT <var> REASON <var>)
#
# RESULT becomes TRUE or FALSE; REASON explains a failure. A destination that is
# already a git checkout is reused.
# Needs COGNITIVE_GIT_EXECUTABLE (set by cognitive_detect_capabilities()).
# ==============================================================================

include_guard(GLOBAL)

include("${CMAKE_CURRENT_LIST_DIR}/Process.cmake")

function(cognitive_git_clone)
    cmake_parse_arguments(PARSE_ARGV 0 _c "" "DEPENDENCY;URL;TAG;DEST;LOG;RESULT;REASON" "")

    if(EXISTS "${_c_DEST}/.git")
        cognitive_log(INFO FETCH 006 "dependency=${_c_DEPENDENCY}")
        set(${_c_RESULT} TRUE PARENT_SCOPE)
        return()
    endif()

    if(NOT _c_URL OR NOT COGNITIVE_GIT_EXECUTABLE)
        set(${_c_RESULT} FALSE PARENT_SCOPE)
        set(${_c_REASON} "no git source or no git" PARENT_SCOPE)
        return()
    endif()

    set(_branch "")
    if(_c_TAG)
        set(_branch --branch "${_c_TAG}")
    endif()

    file(REMOVE_RECURSE "${_c_DEST}")   # a half-finished clone from an earlier run
    cognitive_log(INFO FETCH 002 "dependency=${_c_DEPENDENCY}" "source=${_c_URL}")
    cognitive_run_logged(_rc "${_c_LOG}"
        COMMAND "${COGNITIVE_GIT_EXECUTABLE}" clone --depth 1 ${_branch} "${_c_URL}" "${_c_DEST}")

    if(NOT _rc STREQUAL "0")
        file(REMOVE_RECURSE "${_c_DEST}")
        set(${_c_RESULT} FALSE PARENT_SCOPE)
        set(${_c_REASON} "git clone exited with ${_rc} (log: ${_c_LOG})" PARENT_SCOPE)
        return()
    endif()

    cognitive_log(INFO FETCH 003 "dependency=${_c_DEPENDENCY}")
    set(${_c_RESULT} TRUE PARENT_SCOPE)
endfunction()
