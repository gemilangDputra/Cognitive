# Examples of the cognitive_vision module, apart from the core examples (examples/).
# Built with -DCOGNITIVE_USE_VISION=ON -DCOGNITIVE_BUILD_VISION_EXAMPLES=ON.
add_executable(cognitive_vision_demo demo.cpp)
target_link_libraries(cognitive_vision_demo PRIVATE cognitive::vision cognitive_dev_flags)

# CPU against OpenCL: cognitive_vision_benchmark_opencl --size 1920x1080 (or benchmark_opencl.sh).
if(COGNITIVE_USE_OPENCL)
    add_executable(cognitive_vision_benchmark_opencl benchmark_opencl.cpp)
    target_link_libraries(cognitive_vision_benchmark_opencl PRIVATE cognitive::vision cognitive_dev_flags)
endif()
