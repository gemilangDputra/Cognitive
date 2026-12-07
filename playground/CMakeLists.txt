# Developer scratch space (-DCOGNITIVE_BUILD_PLAYGROUND=ON). Not part of the library.
add_executable(playground main.cpp)
target_link_libraries(playground PRIVATE cognitive::cognitive cognitive::vision)
