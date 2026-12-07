# ==============================================================================
# @file Testing.cmake
# @brief Test helpers shared by the core tests and the modules.
#
#   cognitive_add_test(<name> LINK <libs>...)
#       Builds test_<name>.cpp from the current directory and registers it with CTest.
#
#   cognitive_add_header_check(<target> [MATCH <regex>] [EXCLUDE <regex>]
#                              INCLUDE_DIRS <dirs>... LINK <libs>...)
#       Every public header compiles on its own and twice in a row (include
#       guards). One generated translation unit per header, collected in an
#       OBJECT library that `all` does not build; the CTest test builds it.
#
#   cognitive_add_standalone_check(<target> DIR <dir> LINK <libs>...)
#       Every <dir>/*.cpp includes ONE header and uses what it offers; each is linked as a
#       program, so a header that depends on an umbrella header fails (see the function below).
#       MATCH/EXCLUDE filter the header paths relative to the include dir.
# ==============================================================================

include_guard(GLOBAL)

function(cognitive_add_test name)
    cmake_parse_arguments(PARSE_ARGV 1 _t "" "" "LINK")
    add_executable(test_${name} test_${name}.cpp)
    target_link_libraries(test_${name} PRIVATE ${_t_LINK})
    add_test(NAME ${name} COMMAND test_${name})
endfunction()

function(cognitive_add_header_check target)
    cmake_parse_arguments(PARSE_ARGV 1 _h "" "MATCH;EXCLUDE" "INCLUDE_DIRS;LINK")

    set(_units "")
    foreach(_dir IN LISTS _h_INCLUDE_DIRS)
        file(GLOB_RECURSE _headers CONFIGURE_DEPENDS RELATIVE "${_dir}" "${_dir}/*.hpp")
        foreach(header IN LISTS _headers)
            if(_h_MATCH AND NOT header MATCHES "${_h_MATCH}")
                continue()
            endif()
            if(_h_EXCLUDE AND header MATCHES "${_h_EXCLUDE}")
                continue()
            endif()
            string(MAKE_C_IDENTIFIER "${header}" id)
            set(unit "${CMAKE_CURRENT_BINARY_DIR}/${target}_units/${id}.cpp")
            file(CONFIGURE OUTPUT "${unit}" CONTENT "#include <@header@>\n#include <@header@>\n" @ONLY)
            list(APPEND _units "${unit}")
        endforeach()
    endforeach()

    if(NOT _units)
        return()
    endif()
    add_library(${target} OBJECT EXCLUDE_FROM_ALL ${_units})
    target_link_libraries(${target} PRIVATE ${_h_LINK})
    add_test(NAME ${target}
             COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target ${target})
endfunction()

# ---- standalone check -----------------------------------------------------------------
# cognitive_add_standalone_check(<target> DIR <dir> LINK <libs...>)
# Every <dir>/*.cpp includes ONE library header and uses what it offers. Each is built and linked
# as a program: a header that only works because an umbrella header came first fails to link
# (the definitions it needs are missing). Built on demand, like the header check:
#   cmake --build build --target <target>      or      ctest -R <target>
function(cognitive_add_standalone_check target)
    cmake_parse_arguments(PARSE_ARGV 1 _s "" "DIR" "LINK")
    file(GLOB _sources CONFIGURE_DEPENDS "${_s_DIR}/*.cpp")
    if(NOT _sources)
        return()
    endif()
    set(_programs "")
    foreach(source IN LISTS _sources)
        get_filename_component(name "${source}" NAME_WE)
        add_executable(${target}_${name} EXCLUDE_FROM_ALL "${source}")
        target_link_libraries(${target}_${name} PRIVATE ${_s_LINK})
        list(APPEND _programs ${target}_${name})
    endforeach()
    add_custom_target(${target} DEPENDS ${_programs})
    add_test(NAME ${target}
             COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target ${target})
endfunction()
