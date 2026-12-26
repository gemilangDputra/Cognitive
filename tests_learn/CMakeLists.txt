# Tests of the cognitive_learn module, apart from the core tests (tests/).
# Built with -DCOGNITIVE_USE_LEARN=ON -DCOGNITIVE_BUILD_LEARN_TESTS=ON. Run only these with:
#   ctest --test-dir build/Release -R "learn|optimizer|nn_"
# To add a test: create test_<name>.cpp here and add <name> to the list.
set(COGNITIVE_LEARN_TESTS
    learn_activation
    learn_text
    learn_loss
    learn_loss_extra
    learn_data
    learn_extras
    learn_attention_pool
    learn_transposed_conv
    optimizer
    optimizer_io
    nn_layers
    nn_trainer
    nn_conv1d
    nn_conv_nd
    nn_new_layers
    learn_functional
    learn_sequence
    learn_conv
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

# Every file of standalone/ includes one learn header and must link.
cognitive_add_standalone_check(cognitive_learn_standalone_check
    DIR "${CMAKE_CURRENT_SOURCE_DIR}/standalone"
    LINK cognitive::learn cognitive_dev_flags)
