# ==============================================================================
# @file TargetManager.cmake
# @brief The library target: header-only, so an INTERFACE library.
#
#   target_link_libraries(my_app PRIVATE cognitive::cognitive)
# ==============================================================================

include_guard(GLOBAL)

function(cognitive_setup_target)
    cognitive_log(INFO TARGET 001 "target=cognitive")

    add_library(cognitive INTERFACE)
    add_library(cognitive::cognitive ALIAS cognitive)

    target_compile_features(cognitive INTERFACE cxx_std_20)
    target_include_directories(cognitive INTERFACE
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/generated>)

    # test_version compares the generated version.hpp with the version CMake knows.
    target_compile_definitions(cognitive INTERFACE COGNITIVE_CMAKE_VERSION="${PROJECT_VERSION}")

    # Where the OpenCL kernel sources are read at run time (COGNITIVE_OPENCL_KERNEL_DIR in the environment wins).
    if(COGNITIVE_USE_OPENCL)
        set(_kernels cognitive/kernel/opencl/program)
        target_compile_definitions(cognitive INTERFACE
            "COGNITIVE_OPENCL_KERNEL_DIR=\"$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include/${_kernels}>$<INSTALL_INTERFACE:$<INSTALL_PREFIX>/${CMAKE_INSTALL_INCLUDEDIR}/${_kernels}>\"")
    endif()

    # Whatever the dependencies and backends asked to be linked.
    get_property(_links GLOBAL PROPERTY COGNITIVE_LINK_TARGETS)
    if(_links)
        list(REMOVE_DUPLICATES _links)
        target_link_libraries(cognitive INTERFACE ${_links})
    endif()

    cognitive_log(INFO TARGET 002 "target=cognitive")
endfunction()
