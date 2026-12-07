#pragma once

/**
 * @file module.hpp
 * @brief Guard shared by every cognitive_vision header.
 *
 * The vision headers live in their own module directory, include/cognitive_vision/,
 * next to include/cognitive/ (the main module, always on). The library behind them
 * (`cognitive_vision`) exists only when it is switched on:
 *
 *     cmake -B build -DCOGNITIVE_USE_VISION=ON
 *     target_link_libraries(my_app PRIVATE cognitive::vision)
 *
 * Without it, including a vision header stops here with a clear message
 * instead of failing later at link time.
 */

#include <cognitive/config.hpp>

#if !COGNITIVE_HAS_VISION
#error "cognitive_vision is not enabled: configure with -DCOGNITIVE_USE_VISION=ON and link cognitive::vision"
#endif

#include <cognitive_vision/config.hpp>
