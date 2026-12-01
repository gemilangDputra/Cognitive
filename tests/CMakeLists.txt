# One executable per file; each is registered with CTest.
foreach(name construct view reshape print thread ops error autograd blas parallel requires_grad logic reduce diag math inplace_views backend version mathx linalg)
    add_executable(test_${name} test_${name}.cpp)
    target_link_libraries(test_${name} PRIVATE cognitive::cognitive cognitive_dev_flags)
    add_test(NAME ${name} COMMAND test_${name})
endforeach()

# ---------------------------------------------------------------------------
# Every public header must compile on its own (no hidden include order) and
# twice in a row (include guards). One generated translation unit per header;
# the objects are built by the `header_self_contained` test, not by `all`.
# ---------------------------------------------------------------------------
file(GLOB_RECURSE _cognitive_headers CONFIGURE_DEPENDS
     RELATIVE "${PROJECT_SOURCE_DIR}/include" "${PROJECT_SOURCE_DIR}/include/*.hpp")
set(_cognitive_header_units "")
foreach(header IN LISTS _cognitive_headers)
    string(MAKE_C_IDENTIFIER "${header}" id)
    set(unit "${CMAKE_CURRENT_BINARY_DIR}/header_check/${id}.cpp")
    file(CONFIGURE OUTPUT "${unit}" CONTENT "#include <@header@>\n#include <@header@>\n" @ONLY)
    list(APPEND _cognitive_header_units "${unit}")
endforeach()
add_library(cognitive_header_check OBJECT EXCLUDE_FROM_ALL ${_cognitive_header_units})
target_link_libraries(cognitive_header_check PRIVATE cognitive::cognitive cognitive_dev_flags)
add_test(NAME header_self_contained
         COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target cognitive_header_check)
