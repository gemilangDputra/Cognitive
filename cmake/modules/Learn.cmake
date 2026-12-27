option(COGNITIVE_USE_LEARN "Build the learn module (neural networks, optimisers, ...)" OFF)

function(cognitive_module_learn)
    # Header only: no dependencies to resolve, no sources to compile.
    add_library(cognitive_learn INTERFACE)
    target_link_libraries(cognitive_learn INTERFACE cognitive::cognitive)
    target_compile_features(cognitive_learn INTERFACE cxx_std_20)
    add_library(cognitive::learn ALIAS cognitive_learn)

    # Where the OpenCL kernels of this module are read at run time.
    if(COGNITIVE_USE_OPENCL)
        set(_kernels cognitive_learn/kernel/opencl/program)
        target_compile_definitions(cognitive_learn INTERFACE
            "COGNITIVE_LEARN_OPENCL_KERNEL_DIR=\"$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include/${_kernels}>$<INSTALL_INTERFACE:$<INSTALL_PREFIX>/${CMAKE_INSTALL_INCLUDEDIR}/${_kernels}>\"")
    endif()

    cognitive_log(INFO MODULE 007 "module=learn")
endfunction()