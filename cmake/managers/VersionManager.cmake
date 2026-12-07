# ==============================================================================
# @file VersionManager.cmake
# @brief The version is defined once, in project(cognitive VERSION ...).
#        This generates <cognitive/version.hpp> from it.
# ==============================================================================

include_guard(GLOBAL)

include(utils/GenerateHeader)
include(utils/Registry)

function(cognitive_setup_version)
    cognitive_log(INFO VERSION 001)

    if(NOT PROJECT_VERSION)
        cognitive_log(FATAL_ERROR VERSION 006)
    endif()
    if(NOT PROJECT_VERSION MATCHES "^[0-9]+\\.[0-9]+\\.[0-9]+")
        cognitive_log(FATAL_ERROR VERSION 011 "version=${PROJECT_VERSION}")
    endif()
    cognitive_log(INFO VERSION 002 "version=${PROJECT_VERSION}")

    cognitive_generate_header(TEMPLATE version.hpp.in OUTPUT cognitive/version.hpp CATEGORY VERSION)
    cognitive_summary_add(version "${PROJECT_VERSION}")
endfunction()
