# ==============================================================================
# @file LogManager.cmake
# @brief Centralized, structured logging for Cognitive's CMake code.
#
# Every message is identified by a CATEGORY and a CODE. The severity and the
# text template of each message live in the registries, not at the call site:
#
#   log/LogCodes.cmake      "CATEGORY|CODE|SEVERITY"
#   log/LogMessages.cmake   "CATEGORY|CODE|Template with {placeholders}."
#
# Output format:
#   [COG-{CATEGORY}-{CODE}] {MESSAGE}
#
# Public functions:
#   cognitive_initialize_logging()
#       Loads and cross-checks both registries. Safe to call more than once.
#
#   cognitive_log(SEVERITY CATEGORY CODE [key=value ...])
#       Emits one message. SEVERITY must match the registry (a mismatch is
#       reported as an author warning and the registry severity is used).
#       Every key=value pair replaces the placeholder {key} in the template.
#       Values must not contain ';'.
#
# Severity behaviour:
#   INFO         message(STATUS)      only when COGNITIVE_VERBOSE is ON
#   WARNING      message(WARNING)
#   ERROR        message(SEND_ERROR)  configuration continues, generation fails
#   FATAL_ERROR  message(FATAL_ERROR) configuration stops
#
# Adding a message:
#   1. add "CATEGORY|CODE|SEVERITY" to LogCodes.cmake
#   2. add "CATEGORY|CODE|text"     to LogMessages.cmake
#   Missing or mismatched pairs are reported by cognitive_initialize_logging().
# ==============================================================================

include_guard(GLOBAL)

include("${CMAKE_CURRENT_LIST_DIR}/LogCodes.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/LogMessages.cmake")

set(_COGNITIVE_LOG_SEVERITIES INFO WARNING ERROR FATAL_ERROR)

# ------------------------------------------------------------------------------
# cognitive_initialize_logging()
# ------------------------------------------------------------------------------
function(cognitive_initialize_logging)

    get_property(_ready GLOBAL PROPERTY COGNITIVE_LOG_READY)
    if(_ready)
        return()
    endif()

    set(_codes_seen "")

    foreach(_entry IN LISTS COGNITIVE_LOG_CODES)
        if(NOT _entry MATCHES "^([A-Z_]+)\\|([0-9]+)\\|([A-Z_]+)$"
           OR NOT CMAKE_MATCH_3 IN_LIST _COGNITIVE_LOG_SEVERITIES)
            message(AUTHOR_WARNING "[Cognitive Logger] Invalid log code entry: ${_entry}")
            continue()
        endif()
        set(_key "${CMAKE_MATCH_1}_${CMAKE_MATCH_2}")
        get_property(_duplicate GLOBAL PROPERTY "COGNITIVE_LOG_SEVERITY_${_key}" SET)
        if(_duplicate)
            message(AUTHOR_WARNING "[Cognitive Logger] Duplicate log code: ${_key}")
        endif()
        set_property(GLOBAL PROPERTY "COGNITIVE_LOG_SEVERITY_${_key}" "${CMAKE_MATCH_3}")
        list(APPEND _codes_seen "${_key}")
    endforeach()

    foreach(_entry IN LISTS COGNITIVE_LOG_MESSAGES)
        if(NOT _entry MATCHES "^([A-Z_]+)\\|([0-9]+)\\|(.+)$")
            message(AUTHOR_WARNING "[Cognitive Logger] Invalid log message entry: ${_entry}")
            continue()
        endif()
        set(_key "${CMAKE_MATCH_1}_${CMAKE_MATCH_2}")
        if(NOT _key IN_LIST _codes_seen)
            message(AUTHOR_WARNING "[Cognitive Logger] Message without a log code: ${_key}")
            continue()
        endif()
        set_property(GLOBAL PROPERTY "COGNITIVE_LOG_TEMPLATE_${_key}" "${CMAKE_MATCH_3}")
    endforeach()

    foreach(_key IN LISTS _codes_seen)
        get_property(_has_template GLOBAL PROPERTY "COGNITIVE_LOG_TEMPLATE_${_key}" SET)
        if(NOT _has_template)
            message(AUTHOR_WARNING "[Cognitive Logger] Log code without a message: ${_key}")
        endif()
    endforeach()

    set_property(GLOBAL PROPERTY COGNITIVE_LOG_READY TRUE)

endfunction()

# ------------------------------------------------------------------------------
# cognitive_log(SEVERITY CATEGORY CODE [key=value ...])
# ------------------------------------------------------------------------------
function(cognitive_log severity category code)

    cognitive_initialize_logging()

    set(_key "${category}_${code}")

    get_property(_registry_severity GLOBAL PROPERTY "COGNITIVE_LOG_SEVERITY_${_key}")
    get_property(_template GLOBAL PROPERTY "COGNITIVE_LOG_TEMPLATE_${_key}")

    if(NOT _registry_severity)
        message(AUTHOR_WARNING "[Cognitive Logger] Unknown log code: ${category}|${code}")
        return()
    endif()

    if(NOT "${severity}" STREQUAL "${_registry_severity}")
        message(AUTHOR_WARNING
            "[Cognitive Logger] Severity mismatch for ${category}|${code}: "
            "registry says '${_registry_severity}', call site says '${severity}'.")
    endif()

    # Informational messages are optional; problems are always shown.
    if(_registry_severity STREQUAL "INFO" AND NOT COGNITIVE_VERBOSE)
        return()
    endif()

    if("${_template}" STREQUAL "")
        message(AUTHOR_WARNING "[Cognitive Logger] Message template not found: ${category}|${code}")
        set(_template "(no message text)")
    endif()

    # Replace {placeholder} with the supplied values.
    foreach(_arg IN LISTS ARGN)
        if(NOT _arg MATCHES "^([^=]+)=(.*)$")
            message(AUTHOR_WARNING "[Cognitive Logger] Invalid argument (expected key=value): ${_arg}")
            continue()
        endif()
        set(_name  "${CMAKE_MATCH_1}")
        set(_value "${CMAKE_MATCH_2}")
        if(_value MATCHES "^\"(.*)\"$")        # "key=value" keeps its quotes in an unquoted argument
            set(_value "${CMAKE_MATCH_1}")
        endif()
        string(REPLACE "{${_name}}" "${_value}" _template "${_template}")
    endforeach()

    set(_text "[COG-${category}-${code}] ${_template}")

    if(_registry_severity STREQUAL "INFO")
        message(STATUS "${_text}")
    elseif(_registry_severity STREQUAL "WARNING")
        message(WARNING "${_text}")
    elseif(_registry_severity STREQUAL "ERROR")
        message(SEND_ERROR "${_text}")
    else()
        message(FATAL_ERROR "${_text}")
    endif()

endfunction()
