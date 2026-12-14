#pragma once

/**
 * @file module.hpp
 * @brief Guard shared by every cognitive_learn header.
 *
 * The learn headers live in their own module directory, include/cognitive_learn/,
 * next to include/cognitive/ (the main module, always on). The library behind them
 * (`cognitive_learn`) exists only when it is switched on:
 *
 *     cmake -B build -DCOGNITIVE_USE_LEARN=ON
 *     target_link_libraries(my_app PRIVATE cognitive::learn)
 *
 * Without it, including a learn header stops here with a clear message
 * instead of failing later at compile or link time.
 */

#include <cognitive/config.hpp>

#if !COGNITIVE_HAS_LEARN
#error "cognitive_learn is not enabled: configure with -DCOGNITIVE_USE_LEARN=ON and link cognitive::learn"
#endif