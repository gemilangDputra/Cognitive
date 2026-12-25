# Tests of the cognitive_wave module, apart from the core tests (tests/).
# Built with -DCOGNITIVE_USE_WAVE=ON -DCOGNITIVE_BUILD_WAVE_TESTS=ON. Run only these with:
#   ctest --test-dir build -R wave
# To add a test: create test_<name>.cpp here and add <name> to the list.
set(COGNITIVE_WAVE_TESTS
    wave_signal
    wave_generation
    wave_processing
    wave_codec
)

foreach(name IN LISTS COGNITIVE_WAVE_TESTS)
    cognitive_add_test(${name} LINK cognitive::wave cognitive_dev_flags)
    target_include_directories(test_${name} PRIVATE "${PROJECT_SOURCE_DIR}/tests")
endforeach()

# Every wave header compiles on its own and twice in a row.
cognitive_add_header_check(cognitive_wave_header_check
    MATCH "^cognitive_wave/"
    EXCLUDE "^cognitive_wave/src/"
    INCLUDE_DIRS
        "${PROJECT_SOURCE_DIR}/include"
        "${PROJECT_BINARY_DIR}/generated"
    LINK
        cognitive::wave cognitive_dev_flags)

# Every wave header works without the umbrella.
cognitive_add_standalone_check(cognitive_wave_standalone_check
    DIR "${CMAKE_CURRENT_SOURCE_DIR}/standalone"
    LINK cognitive::wave cognitive_dev_flags)
