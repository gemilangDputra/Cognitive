# ==============================================================================
# @file ModuleManager.cmake
# @brief Optional modules (vision, ...). The core library is always on.
#
# Every cmake/modules/<Name>.cmake declares COGNITIVE_USE_<NAME> and defines
# cognitive_module_<name>(), which the manager calls when the option is ON.
# The module handles its own conditions, dependencies and CMake inside that
# function; this manager only decides whether it runs.
# ==============================================================================

include_guard(GLOBAL)

include(utils/Registry)

function(cognitive_setup_modules)
    cognitive_load_plugins(module)
    get_property(_names GLOBAL PROPERTY COGNITIVE_PLUGINS_module)
    foreach(_name IN LISTS _names)
        string(TOUPPER "${_name}" _u)
        if(COGNITIVE_USE_${_u})
            cognitive_log(INFO MODULE 001 "module=${_name}")
            cmake_language(CALL cognitive_module_${_name})
            cognitive_log(INFO MODULE 002 "module=${_name}")
            cognitive_summary_add(module "${_name}")
        endif()
    endforeach()
endfunction()
