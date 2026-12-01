cmake_minimum_required(VERSION 3.18)

project(cognitive_playground LANGUAGES CXX)

add_executable(playground main.cpp)

target_link_libraries(playground
    PRIVATE
        cognitive::cognitive
)
