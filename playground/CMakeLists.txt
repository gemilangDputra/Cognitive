# Developer scratch space (-DCOGNITIVE_BUILD_PLAYGROUND=ON). Not part of the library.
add_executable(playground main.cpp)
target_link_libraries(playground PRIVATE cognitive::cognitive)

if(COGNITIVE_USE_VISION)
    target_link_libraries(playground PRIVATE cognitive::vision)
endif()

if(COGNITIVE_USE_LEARN)
    target_link_libraries(playground PRIVATE cognitive::learn)
endif()