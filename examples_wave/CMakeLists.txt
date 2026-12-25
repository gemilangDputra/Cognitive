# Examples of the cognitive_wave module, apart from the core examples (examples/).
# Built with -DCOGNITIVE_USE_WAVE=ON -DCOGNITIVE_BUILD_WAVE_EXAMPLES=ON.
add_executable(cognitive_wave_demo demo.cpp)
target_link_libraries(cognitive_wave_demo PRIVATE cognitive::wave cognitive_dev_flags)
