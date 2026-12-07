# ==============================================================================
# @file Registry.cmake
# @brief What the plug-ins report to the managers, and how plug-ins are loaded.
#
#   cognitive_link_target(<target>...)    the cognitive target will link these
#   cognitive_enable_feature(<FEATURE>)   becomes COGNITIVE_HAS_<FEATURE> in config.hpp
#   cognitive_summary_add(<label> <text>) one line of the configuration summary
#   cognitive_load_plugins(<kind>)        include every cmake/<kind>s/*.cmake once
#
# Everything is stored in GLOBAL properties, so a plug-in file can be included
# from inside a function without losing what it declares.
# ==============================================================================

include_guard(GLOBAL)

function(cognitive_link_target)
    set_property(GLOBAL APPEND PROPERTY COGNITIVE_LINK_TARGETS ${ARGN})
endfunction()

function(cognitive_enable_feature)
    set_property(GLOBAL APPEND PROPERTY COGNITIVE_FEATURES ${ARGN})
endfunction()

function(cognitive_summary_add label)
    string(JOIN " " _text ${ARGN})
    string(REPLACE ";" "," _text "${_text}")
    set_property(GLOBAL APPEND PROPERTY COGNITIVE_SUMMARY "${label}=${_text}")
endfunction()

# kind: dependency | backend | module. Safe to call more than once.
# The plug-in names (file names without ".cmake") end up in COGNITIVE_PLUGINS_<kind>.
function(cognitive_load_plugins kind)
    get_property(_loaded GLOBAL PROPERTY COGNITIVE_PLUGINS_LOADED_${kind})
    if(_loaded)
        return()
    endif()
    set_property(GLOBAL PROPERTY COGNITIVE_PLUGINS_LOADED_${kind} TRUE)

    if(kind STREQUAL "dependency")
        set(_dir "dependencies")
    else()
        set(_dir "${kind}s")
    endif()

    file(GLOB _files CONFIGURE_DEPENDS "${COGNITIVE_CMAKE_DIR}/${_dir}/*.cmake")
    list(SORT _files)
    set(_names "")
    foreach(_file IN LISTS _files)
        get_filename_component(_name "${_file}" NAME_WE)
        string(TOLOWER "${_name}" _name)   # BLAS.cmake -> blas, cognitive_backend_blas()
        include("${_file}")
        list(APPEND _names "${_name}")
    endforeach()
    set_property(GLOBAL PROPERTY COGNITIVE_PLUGINS_${kind} "${_names}")
endfunction()
