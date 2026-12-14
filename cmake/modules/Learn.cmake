option(COGNITIVE_USE_LEARN "Build the learn module (neural networks, optimisers, ...)" OFF)

function(cognitive_module_learn)
    # Header only: no dependencies to resolve, no sources to compile.
    add_library(cognitive_learn INTERFACE)
    target_link_libraries(cognitive_learn INTERFACE cognitive::cognitive)
    target_compile_features(cognitive_learn INTERFACE cxx_std_20)
    add_library(cognitive::learn ALIAS cognitive_learn)

    cognitive_log(INFO MODULE 007 "module=learn")
endfunction()