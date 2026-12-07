# ==============================================================================
# @file BackendManager.cmake
# @brief Optional accelerators (BLAS, LAPACK, Eigen, oneDNN). Native stays the default.
#
# Every cmake/backends/<Name>.cmake declares COGNITIVE_USE_<NAME> and the
# dependency behind it, and defines cognitive_backend_<name>(), which the manager
# calls when the option is ON. A backend the user asked for is required: it goes
# through the dependency procedure (system, TRY_INSTALL, FORCE_INSTALL).
# ==============================================================================

include_guard(GLOBAL)

include(utils/Registry)

# cognitive_backend_from_dependency(<dependency> [FEATURES <FEATURE>...])
# The usual backend: resolve one dependency, link it, switch the features on.
function(cognitive_backend_from_dependency name)
    cmake_parse_arguments(PARSE_ARGV 1 _b "" "" "FEATURES")
    cognitive_resolve_dependency(${name} REQUIRED)
    cognitive_dependency_targets(${name} _targets)
    cognitive_link_target(${_targets})
    cognitive_enable_feature(${_b_FEATURES})
endfunction()

function(cognitive_setup_backends)
    cognitive_load_plugins(backend)
    get_property(_names GLOBAL PROPERTY COGNITIVE_PLUGINS_backend)
    foreach(_name IN LISTS _names)
        string(TOUPPER "${_name}" _u)
        if(COGNITIVE_USE_${_u})
            cognitive_log(INFO BACKEND 001 "backend=${_name}")
            cmake_language(CALL cognitive_backend_${_name})
            cognitive_log(INFO BACKEND 002 "backend=${_name}")
            cognitive_summary_add(backend "${_name}")
        endif()
    endforeach()
endfunction()
