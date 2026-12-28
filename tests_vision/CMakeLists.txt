# Tests of the cognitive_vision module, apart from the core tests (tests/).
# Built with -DCOGNITIVE_USE_VISION=ON -DCOGNITIVE_BUILD_VISION_TESTS=ON. Run only these with:
#   ctest --test-dir build -R vision
# To add a test: create test_<name>.cpp here and add <name> to the list.
set(COGNITIVE_VISION_TESTS
    vision_image
    vision_color
    vision_transform
    vision_filter
    vision_edge
    vision_segmentation
    vision_morphology
    vision_feature
    vision_convert
    vision_methods
    vision_video
)
if(COGNITIVE_USE_OPENCL)
    list(APPEND COGNITIVE_VISION_TESTS vision_opencl)
endif()

foreach(name IN LISTS COGNITIVE_VISION_TESTS)
    cognitive_add_test(${name} LINK cognitive::vision cognitive_dev_flags)
    target_include_directories(test_${name} PRIVATE "${PROJECT_SOURCE_DIR}/tests")
endforeach()
if(COGNITIVE_USE_OPENCL)
    set_tests_properties(vision_opencl PROPERTIES SKIP_RETURN_CODE 77)
endif()

# Every vision header compiles on its own and twice in a row.
cognitive_add_header_check(cognitive_vision_header_check
    MATCH "^cognitive_vision/"
    EXCLUDE "^cognitive_vision/src/"
    INCLUDE_DIRS
        "${PROJECT_SOURCE_DIR}/include"
        "${PROJECT_BINARY_DIR}/generated"
    LINK
        cognitive::vision cognitive_dev_flags)

# Every vision header works without an umbrella: each file of standalone/ includes one header and
# must link (see cognitive_add_standalone_check).
cognitive_add_standalone_check(cognitive_vision_standalone_check
    DIR "${CMAKE_CURRENT_SOURCE_DIR}/standalone"
    LINK cognitive::vision cognitive_dev_flags)
