# Tests of the cognitive_learn module, apart from the core tests (tests/).
# Built with -DCOGNITIVE_USE_LEARN=ON -DCOGNITIVE_BUILD_LEARN_TESTS=ON. Run only these with:
#   ctest --test-dir build/Release -R "learn|optimizer|nn_"
# To add a test: create test_<name>.cpp here and add <name> to the list.
set(COGNITIVE_LEARN_TESTS
    learn_activation
    learn_text
    learn_loss
    optimizer
    optimizer_io
    nn_layers
    nn_trainer
    nn_conv1d
    nn_conv_nd
    nn_new_layers
    learn_functional
)

foreach(name IN LISTS COGNITIVE_LEARN_TESTS)
    cognitive_add_test(${name} LINK cognitive::learn cognitive_dev_flags)
    target_include_directories(test_${name} PRIVATE "${PROJECT_SOURCE_DIR}/tests")
endforeach()

# Every learn header compiles on its own and twice in a row.
cognitive_add_header_check(cognitive_learn_header_check
    MATCH "^cognitive_learn/"
    INCLUDE_DIRS
        "${PROJECT_SOURCE_DIR}/include"
        "${PROJECT_BINARY_DIR}/generated"
    LINK
        cognitive::learn cognitive_dev_flags)
