# ==============================================================================
# @file InstallManager.cmake
# @brief Install rules and the CMake package used by find_package(cognitive).
#
#   find_package(cognitive 1.0 CONFIG REQUIRED [COMPONENTS learn vision wave])
#   target_link_libraries(my_app PRIVATE cognitive::cognitive)
#
# Only what this configuration enabled is installed.
# ==============================================================================

include_guard(GLOBAL)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

# Append the code that finds (or recreates) one imported target to <out>.
function(_cognitive_package_dependency target out)
    set(_code "${${out}}")
    set(_package "")
    if(target MATCHES "^spdlog::")
        set(_package spdlog)
    elseif(target STREQUAL "Eigen3::Eigen")
        set(_package Eigen3)
    elseif(target STREQUAL "DNNL::dnnl")
        set(_package dnnl)
    elseif(target STREQUAL "SndFile::sndfile")
        get_target_property(_links ${target} INTERFACE_LINK_LIBRARIES)
        if(NOT COGNITIVE_SNDFILE_LIBRARY OR NOT _links STREQUAL COGNITIVE_SNDFILE_LIBRARY)
            set(_package SndFile)
        endif()
    endif()

    if(_package)
        # HINTS: the copy used for this build, which may live in libraries/.
        string(APPEND _code "find_dependency(${_package} CONFIG HINTS \"${${_package}_DIR}\")\n")
    elseif(target STREQUAL "Threads::Threads")
        string(APPEND _code "set(THREADS_PREFER_PTHREAD_FLAG ON)\nfind_dependency(Threads)\n")
    elseif(target STREQUAL "OpenCL::OpenCL")
        string(APPEND _code "find_dependency(OpenCL)\n")
    elseif(target MATCHES "^(BLAS|LAPACK)::")
        set(_name ${CMAKE_MATCH_1})
        if(BLA_VENDOR)
            string(APPEND _code "if(NOT DEFINED BLA_VENDOR)\n  set(BLA_VENDOR \"${BLA_VENDOR}\")\nendif()\n")
        endif()
        string(APPEND _code "find_dependency(${_name})\n")
    else()
        # Targets made by cognitive's own find functions (FFmpeg, stb, libsndfile without
        # a CMake package): recreate them with the paths of this build.
        string(APPEND _code "if(NOT TARGET ${target})\n  add_library(${target} INTERFACE IMPORTED)\n")
        foreach(_property INTERFACE_INCLUDE_DIRECTORIES INTERFACE_LINK_LIBRARIES INTERFACE_LINK_OPTIONS)
            get_target_property(_value ${target} ${_property})
            if(_value)
                string(APPEND _code "  set_property(TARGET ${target} PROPERTY ${_property} \"${_value}\")\n")
            endif()
        endforeach()
        string(APPEND _code "endif()\n")
    endif()
    set(${out} "${_code}" PARENT_SCOPE)
endfunction()

function(cognitive_setup_install)
    option(COGNITIVE_INSTALL "Generate the install rules" ${COGNITIVE_IS_TOP_LEVEL})
    if(NOT COGNITIVE_INSTALL)
        return()
    endif()

    set(_package_dir "${CMAKE_INSTALL_LIBDIR}/cmake/cognitive")
    set(_targets cognitive)
    set(_modules "")
    set(_header_dirs cognitive)
    set(_compiled "")

    foreach(_module learn vision wave)
        string(TOUPPER ${_module} _u)
        if(COGNITIVE_USE_${_u})
            list(APPEND _targets cognitive_${_module})
            list(APPEND _modules ${_module})
            list(APPEND _header_dirs cognitive_${_module})
            set_target_properties(cognitive_${_module} PROPERTIES EXPORT_NAME ${_module})
        endif()
    endforeach()

    target_include_directories(cognitive INTERFACE $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)

    install(TARGETS ${_targets} EXPORT cognitiveTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

    foreach(_dir IN LISTS _header_dirs)
        foreach(_root "${PROJECT_SOURCE_DIR}/include" "${PROJECT_BINARY_DIR}/generated")
            if(IS_DIRECTORY "${_root}/${_dir}")
                install(DIRECTORY "${_root}/${_dir}"
                    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
                    FILES_MATCHING PATTERN "*.hpp" PATTERN "*.cl"
                    PATTERN "src" EXCLUDE)
            endif()
        endforeach()
    endforeach()

    install(EXPORT cognitiveTargets
        NAMESPACE cognitive::
        DESTINATION ${_package_dir})

    # Everything the installed targets link to has to exist in the consumer's project.
    set(_links "")
    foreach(_target IN LISTS _targets)
        foreach(_property INTERFACE_LINK_LIBRARIES LINK_LIBRARIES)
            get_target_property(_value ${_target} ${_property})
            if(_value)
                list(APPEND _links ${_value})
            endif()
        endforeach()
    endforeach()
    list(APPEND _links ${COGNITIVE_VISION_LINK_TARGETS} ${COGNITIVE_WAVE_LINK_TARGETS})
    list(REMOVE_DUPLICATES _links)

    # A static library records its private links as $<LINK_ONLY:x>.
    list(TRANSFORM _links REPLACE "^\\$<LINK_ONLY:(.*)>$" "\\1")
    list(REMOVE_DUPLICATES _links)

    set(COGNITIVE_PACKAGE_DEPENDENCIES "")
    foreach(_link IN LISTS _links)
        if(_link MATCHES "::" AND NOT _link MATCHES "^cognitive::" AND TARGET ${_link})
            _cognitive_package_dependency(${_link} COGNITIVE_PACKAGE_DEPENDENCIES)
        endif()
    endforeach()
    set(COGNITIVE_PACKAGE_MODULES "${_modules}")

    configure_package_config_file(
        "${COGNITIVE_CMAKE_DIR}/templates/cognitiveConfig.cmake.in"
        "${PROJECT_BINARY_DIR}/package/cognitiveConfig.cmake"
        INSTALL_DESTINATION ${_package_dir})
    write_basic_package_version_file(
        "${PROJECT_BINARY_DIR}/package/cognitiveConfigVersion.cmake"
        COMPATIBILITY SameMajorVersion)
    install(FILES
        "${PROJECT_BINARY_DIR}/package/cognitiveConfig.cmake"
        "${PROJECT_BINARY_DIR}/package/cognitiveConfigVersion.cmake"
        DESTINATION ${_package_dir})

    install(FILES "${PROJECT_SOURCE_DIR}/LICENSE" DESTINATION ${CMAKE_INSTALL_DOCDIR})
endfunction()
