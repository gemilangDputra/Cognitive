add_executable(cognitive_demo demo.cpp)
target_link_libraries(cognitive_demo PRIVATE cognitive::cognitive cognitive_dev_flags)
