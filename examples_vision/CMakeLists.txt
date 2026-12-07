# Examples of the cognitive_vision module, apart from the core examples (examples/).
# Built with -DCOGNITIVE_USE_VISION=ON -DCOGNITIVE_BUILD_VISION_EXAMPLES=ON.
add_executable(cognitive_vision_demo demo.cpp)
target_link_libraries(cognitive_vision_demo PRIVATE cognitive::vision cognitive_dev_flags)
