#pragma once

#include <concepts>

/**
 * @file lapack_base.hpp
 * @brief What every LAPACK kernel header shares: the integer width and the supported element types.
 *
 * Integers are `int` (LP64); define `COGNITIVE_LAPACK_INT` for another width.
 */

#ifndef COGNITIVE_LAPACK_INT
#define COGNITIVE_LAPACK_INT int
#endif

namespace cognitive::backend {
    template<class T>
    concept lapack_scalar = std::same_as<T, float> || std::same_as<T, double>;
}
