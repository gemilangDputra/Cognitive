#pragma once

/**
 * @file module.hpp
 * @brief Guard shared by every cognitive_wave header.
 *
 * The wave headers live in their own module directory, include/cognitive_wave/,
 * next to include/cognitive/ (the main module, always on). The library behind them
 * (`cognitive_wave`) exists only when it is switched on:
 *
 *     cmake -B build -DCOGNITIVE_USE_WAVE=ON
 *     target_link_libraries(my_app PRIVATE cognitive::wave)
 *
 * Without it, including a wave header stops here with a clear message
 * instead of failing later at link time.
 */

#include <cognitive/config.hpp>

#if !COGNITIVE_HAS_WAVE
#error "cognitive_wave is not enabled: configure with -DCOGNITIVE_USE_WAVE=ON and link cognitive::wave"
#endif
