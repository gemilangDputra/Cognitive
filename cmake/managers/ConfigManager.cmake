# ==============================================================================
# @file ConfigManager.cmake
# @brief Generates <cognitive/config.hpp>: which backends and modules are on.
#
# COGNITIVE_HAS_<NAME> is 1 for every backend that reported its feature
# (cognitive_enable_feature) and for every module whose COGNITIVE_USE_<NAME>
# option is ON. Anything else is 0.
# ==============================================================================

include_guard(GLOBAL)

include(utils/GenerateHeader)
include(utils/Registry)

function(cognitive_setup_configs)
    get_property(_features GLOBAL PROPERTY COGNITIVE_FEATURES)
    foreach(_feature IN LISTS _features)
        set(COGNITIVE_HAS_${_feature} TRUE)
    endforeach()

    cognitive_load_plugins(module)
    get_property(_modules GLOBAL PROPERTY COGNITIVE_PLUGINS_module)
    foreach(_module IN LISTS _modules)
        string(TOUPPER "${_module}" _u)
        if(COGNITIVE_USE_${_u})
            set(COGNITIVE_HAS_${_u} TRUE)
        endif()
    endforeach()

    cognitive_generate_header(TEMPLATE cognitive.config.hpp.in OUTPUT cognitive/config.hpp CATEGORY CONFIG)
endfunction()
