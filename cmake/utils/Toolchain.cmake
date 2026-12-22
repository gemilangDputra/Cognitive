# ==============================================================================
# @file Toolchain.cmake
# @brief Compiler defaults and the warning/sanitizer flags of our own targets.
#
#   cognitive_toolchain_defaults()   macro: top-level compiler defaults
#   cognitive_add_dev_flags()        creates the INTERFACE target cognitive_dev_flags
# ==============================================================================

include_guard(GLOBAL)

# A macro on purpose: the defaults belong to the caller's directory scope.
macro(cognitive_toolchain_defaults)
    if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
        set(CMAKE_BUILD_TYPE Debug CACHE STRING "Build type" FORCE)
    endif()
    set(CMAKE_CXX_EXTENSIONS OFF)
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
endmacro()

function(cognitive_add_dev_flags)
    if(TARGET cognitive_dev_flags)
        return()
    endif()
    add_library(cognitive_dev_flags INTERFACE)

    if(MSVC)
        target_compile_options(cognitive_dev_flags INTERFACE /W4)
    else()
        target_compile_options(cognitive_dev_flags INTERFACE -Wall -Wextra -Wpedantic)
    endif()

    if(COGNITIVE_SANITIZER)
        # Accept a list: "address,undefined" (commas) or "address;undefined" (CMake list).
        string(REPLACE "," ";" _san_list "${COGNITIVE_SANITIZER}")

        set(_san_allowed address thread undefined)
        foreach(_san IN LISTS _san_list)
            if(NOT _san IN_LIST _san_allowed)
                cognitive_log(FATAL_ERROR DEVELOP 003
                    "sanitizer=${_san}" "reason=address, thread, undefined")
                return()
            endif()
        endforeach()

        # address and thread cannot be used together (the compiler rejects it too).
        if("address" IN_LIST _san_list AND "thread" IN_LIST _san_list)
            cognitive_log(FATAL_ERROR DEVELOP 003
                "sanitizer=address,thread" "reason=address and thread cannot be combined")
            return()
        endif()

        string(REPLACE ";" "," _san_flag "${_san_list}")
        target_compile_options(cognitive_dev_flags INTERFACE
            -fsanitize=${_san_flag} -fno-omit-frame-pointer)
        target_link_options(cognitive_dev_flags INTERFACE
            -fsanitize=${_san_flag})
        cognitive_log(INFO DEVELOP 002 "sanitizer=${_san_flag}")
    endif()
endfunction()
