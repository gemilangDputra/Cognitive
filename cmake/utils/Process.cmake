# ==============================================================================
# @file Process.cmake
# @brief Run an external command and keep its output in a log file.
#
#   cognitive_run_logged(<result-var> <logfile> COMMAND <cmd>... [WORKING_DIRECTORY <dir>])
#
# <result-var> receives the exit code ("0" means success). stdout and stderr are
# merged into <logfile>, so a failed step can be inspected afterwards.
# ==============================================================================

include_guard(GLOBAL)

function(cognitive_run_logged result logfile)
    cmake_parse_arguments(PARSE_ARGV 2 _p "" "WORKING_DIRECTORY" "COMMAND")

    get_filename_component(_logdir "${logfile}" DIRECTORY)
    file(MAKE_DIRECTORY "${_logdir}")

    set(_wd "")
    if(_p_WORKING_DIRECTORY)
        file(MAKE_DIRECTORY "${_p_WORKING_DIRECTORY}")
        set(_wd WORKING_DIRECTORY "${_p_WORKING_DIRECTORY}")
    endif()

    execute_process(
        COMMAND ${_p_COMMAND}
        ${_wd}
        RESULT_VARIABLE _rc
        OUTPUT_FILE "${logfile}"
        ERROR_FILE "${logfile}")

    set(${result} "${_rc}" PARENT_SCOPE)
endfunction()
