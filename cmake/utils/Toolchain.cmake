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
        if(NOT COGNITIVE_SANITIZER MATCHES "^(address|thread|undefined)$")
            cognitive_log(FATAL_ERROR DEVELOP 003
                "sanitizer=${COGNITIVE_SANITIZER}" "reason=address, thread, undefined")
            return()
        endif()
        target_compile_options(cognitive_dev_flags INTERFACE
            -fsanitize=${COGNITIVE_SANITIZER} -fno-omit-frame-pointer)
        target_link_options(cognitive_dev_flags INTERFACE
            -fsanitize=${COGNITIVE_SANITIZER})
        cognitive_log(INFO DEVELOP 002 "sanitizer=${COGNITIVE_SANITIZER}")
    endif()
endfunction()
