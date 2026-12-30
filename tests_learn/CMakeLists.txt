# Tests of the cognitive_learn module, apart from the core tests (tests/).
# Built with -DCOGNITIVE_USE_LEARN=ON -DCOGNITIVE_BUILD_LEARN_TESTS=ON. Run only these with:
#   ctest --test-dir build/Release -R "learn|optimizer|nn_"
# To add a test: create test_<name>.cpp here and add <name> to the list.
set(COGNITIVE_LEARN_TESTS
    learn_activation
    learn_text
    learn_loss
    learn_loss_extra
    learn_loss_dispatch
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
    learn_tree_regression
    learn_linear_regression
    learn_more_regression
    learn_tree_classification
    learn_ensembles
    learn_classifiers
    learn_elastic_net_svr
    learn_svc_loss
)

if(COGNITIVE_USE_OPENCL)
    list(APPEND COGNITIVE_LEARN_TESTS learn_device learn_functional_device nn_device learn_opencl_backend)
endif()

foreach(name IN LISTS COGNITIVE_LEARN_TESTS)
    cognitive_add_test(${name} LINK cognitive::learn cognitive_dev_flags)
    target_include_directories(test_${name} PRIVATE "${PROJECT_SOURCE_DIR}/tests")
endforeach()

if(COGNITIVE_USE_OPENCL)
    set_tests_properties(learn_device learn_functional_device nn_device PROPERTIES SKIP_RETURN_CODE 77)
    # The same test with device checks forced on and off.
    foreach(name learn_device learn_functional_device)
        foreach(mode 0 1)
            add_executable(test_${name}_checks${mode} test_${name}.cpp)
            target_link_libraries(test_${name}_checks${mode} PRIVATE $<TARGET_PROPERTY:test_${name},LINK_LIBRARIES>)
            target_include_directories(test_${name}_checks${mode} PRIVATE $<TARGET_PROPERTY:test_${name},INCLUDE_DIRECTORIES>)
            target_compile_definitions(test_${name}_checks${mode} PRIVATE COGNITIVE_LEARN_DEVICE_CHECKS=${mode})
            add_test(NAME ${name}_checks${mode} COMMAND test_${name}_checks${mode})
            set_tests_properties(${name}_checks${mode} PROPERTIES SKIP_RETURN_CODE 77)
        endforeach()
    endforeach()
endif()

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
