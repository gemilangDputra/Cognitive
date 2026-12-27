#pragma once

/**
 * @file device_checks.hpp
 * @brief Whether value checks on non-CPU tensors read a result back from the device.
 *
 * On (the default without `NDEBUG`): bad targets raise and a non-finite gradient norm skips the step,
 * at the cost of waiting for the device once per call.
 * Off (the default with `NDEBUG`): nothing is read back. A bad target gives a NaN loss, and a
 * non-finite gradient norm is NOT caught: it can write NaN or Inf into the parameters.
 * Define `COGNITIVE_LEARN_DEVICE_CHECKS` as 0 or 1 (the same in every translation unit) to choose.
 * CPU tensors are always checked.
 */

#ifndef COGNITIVE_LEARN_DEVICE_CHECKS
#  ifdef NDEBUG
#    define COGNITIVE_LEARN_DEVICE_CHECKS 0
#  else
#    define COGNITIVE_LEARN_DEVICE_CHECKS 1
#  endif
#endif

namespace cognitive::learn::config {
    inline constexpr bool device_checks = COGNITIVE_LEARN_DEVICE_CHECKS != 0;
}
