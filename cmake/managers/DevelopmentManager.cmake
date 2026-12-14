# ==============================================================================
# @file DevelopmentManager.cmake
# @brief Tests, examples (core, vision and learn), the playground, warning and sanitizer flags.
#        Everything here builds on the cognitive target.
# ==============================================================================

include_guard(GLOBAL)

include(utils/Toolchain)
include(utils/Testing)

function(cognitive_setup_development)
    # The vision tests and examples need the vision module; with it off they are skipped.
    set(_vision_tests OFF)
    set(_vision_examples OFF)
    if(COGNITIVE_USE_VISION)
        set(_vision_tests ${COGNITIVE_BUILD_VISION_TESTS})
        set(_vision_examples ${COGNITIVE_BUILD_VISION_EXAMPLES})
    else()
        # Only warn when the person asked for them on the command line.
        foreach(_o COGNITIVE_BUILD_VISION_TESTS COGNITIVE_BUILD_VISION_EXAMPLES)
            if(${_o} AND NOT COGNITIVE_IS_TOP_LEVEL)
                cognitive_log(WARNING DEVELOP 009 "option=${_o}")
            endif()
        endforeach()
    endif()

    # The learn tests need the learn module; with it off they are skipped.
    set(_learn_tests OFF)
    if(COGNITIVE_USE_LEARN)
        set(_learn_tests ${COGNITIVE_BUILD_LEARN_TESTS})
    elseif(COGNITIVE_BUILD_LEARN_TESTS AND NOT COGNITIVE_IS_TOP_LEVEL)
        cognitive_log(WARNING DEVELOP 011 "option=COGNITIVE_BUILD_LEARN_TESTS")
    endif()

    if(NOT (COGNITIVE_BUILD_TESTS OR COGNITIVE_BUILD_EXAMPLES OR COGNITIVE_BUILD_PLAYGROUND
            OR _vision_tests OR _vision_examples OR _learn_tests))
        return()
    endif()

    cognitive_log(INFO DEVELOP 001)
    cognitive_add_dev_flags()

    if(COGNITIVE_BUILD_EXAMPLES)
        cognitive_log(INFO DEVELOP 005)
        add_subdirectory(examples)
    endif()
    if(COGNITIVE_BUILD_TESTS)
        cognitive_log(INFO DEVELOP 004)
        add_subdirectory(tests)
    endif()
    if(_vision_examples)
        cognitive_log(INFO DEVELOP 008)
        add_subdirectory(examples_vision)
    endif()
    if(_vision_tests)
        cognitive_log(INFO DEVELOP 007)
        add_subdirectory(tests_vision)
    endif()
    if(_learn_tests)
        cognitive_log(INFO DEVELOP 010)
        add_subdirectory(tests_learn)
    endif()
    if(COGNITIVE_BUILD_PLAYGROUND)
        cognitive_log(INFO DEVELOP 006)
        add_subdirectory(playground)
    endif()
endfunction()
