# One executable per test_<name>.cpp, each registered with CTest.
# To add a test: create test_<name>.cpp and add <name> to the list below.
set(COGNITIVE_TESTS
    autograd
    backend
    blas
    construct
    decomp
    device
    diag
    dispatch_autograd
    error
    hardening
    inplace_views
    io
    join
    linalg
    logic
    math
    mathx
    numeric_traits
    ops
    parallel
    print
    reduce
    requires_grad
    reshape
    thread
    version
    view
)

if(COGNITIVE_USE_OPENCL)
    list(APPEND COGNITIVE_TESTS opencl opencl_tensor opencl_ops opencl_kernels opencl_linalg)
endif()

foreach(name IN LISTS COGNITIVE_TESTS)
    cognitive_add_test(${name} LINK cognitive::cognitive cognitive_dev_flags)
endforeach()
if(COGNITIVE_USE_OPENCL)
    set_tests_properties(opencl opencl_tensor opencl_ops opencl_kernels opencl_linalg PROPERTIES SKIP_RETURN_CODE 77)
endif()

# Every public header, source and generated, compiles on its own and twice in a row.
# The headers of include/cognitive_vision/, cognitive_learn/ and cognitive_wave/ belong to optional modules
# and are checked by their own tests (they refuse to compile when the module is not enabled).
set(COGNITIVE_HEADER_CHECK_EXCLUDE "^cognitive_(vision|learn|wave)/")
if(NOT COGNITIVE_USE_OPENCL)
    string(APPEND COGNITIVE_HEADER_CHECK_EXCLUDE "|^cognitive/device/opencl/")
endif()
cognitive_add_header_check(cognitive_header_check
    EXCLUDE "${COGNITIVE_HEADER_CHECK_EXCLUDE}"
    INCLUDE_DIRS
        "${PROJECT_SOURCE_DIR}/include"
        "${PROJECT_BINARY_DIR}/generated"
    LINK
        cognitive::cognitive cognitive_dev_flags)

# Every library header works without an umbrella: each file of standalone/ includes one header and
# must link (see cognitive_add_standalone_check).
cognitive_add_standalone_check(cognitive_standalone_check
    DIR "${CMAKE_CURRENT_SOURCE_DIR}/standalone"
    LINK cognitive::cognitive cognitive_dev_flags)
