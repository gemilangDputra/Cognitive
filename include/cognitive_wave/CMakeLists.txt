# ==============================================================================
# cognitive_wave: signals, generators, signal operations and audio files. Added by
# cmake/modules/Wave.cmake when -DCOGNITIVE_USE_WAVE=ON. It has no include/ of its own:
# the public headers are <cognitive_wave/cognitive_wave.hpp> and <cognitive_wave/*.hpp>
# in the main include/.
#
# Reads COGNITIVE_WAVE_LINK_TARGETS (libsndfile) from Wave.cmake.
# ==============================================================================

add_library(cognitive_wave
    src/codec/decoder.cpp
    src/codec/encoder.cpp
    src/codec/format.cpp
    src/generation/discrete.cpp
    src/generation/noise.cpp
    src/generation/periodic.cpp
    src/processing/amplitude.cpp
    src/processing/mix.cpp
    src/processing/resize.cpp
    src/processing/time.cpp
    src/processing/window.cpp
    src/signal/methods.cpp
    src/signal/signal.cpp)
add_library(cognitive::wave ALIAS cognitive_wave)

target_link_libraries(cognitive_wave PUBLIC cognitive::cognitive)
# libsndfile is used only inside the .cpp files: consumers do not need its header.
target_link_libraries(cognitive_wave PRIVATE ${COGNITIVE_WAVE_LINK_TARGETS})
# The private helpers are included as "detail/...", "codec/...": relative to src/.
target_include_directories(cognitive_wave PRIVATE src)
target_compile_features(cognitive_wave PUBLIC cxx_std_20)
