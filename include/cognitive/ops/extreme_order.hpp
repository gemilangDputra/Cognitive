#pragma once

#include <limits>

/**
 * @file extreme_order.hpp
 * @brief The NaN rule shared by `max` / `min` / `argmax` / `argmin`.
 *
 * `a < b` is false whenever a NaN is involved, so a plain "replace the best when the candidate is better" scan
 * gives an answer that depends on where the NaN sits: a leading NaN stays (nothing is ever "better" than it),
 * a NaN further on is skipped. The scans use `extreme_replaces` instead: **a NaN beats every number, and the
 * first NaN stays**, wherever it is. That matches `maximum()`, `minimum()` and `norm()` (NaN propagates, like
 * numpy). Types without a quiet NaN (integers, user-defined numbers) are not affected.
 */

namespace cognitive::detail {
    /// `x` is a NaN (always false for types that have none).
    template<class T>
    constexpr bool is_nan_value(const T& x) {
        if constexpr (std::numeric_limits<T>::has_quiet_NaN) return x != x;
        else return false;
    }

    /// Whether `candidate` takes over from `best`; `better(candidate, best)` is the ordinary comparison.
    template<class T, class Better>
    constexpr bool extreme_replaces(const T& candidate, const T& best, Better better) {
        if constexpr (std::numeric_limits<T>::has_quiet_NaN) {
            if (best != best) return false;       // a NaN already won: the first one stays
            if (candidate != candidate) return true;
        }
        return better(candidate, best);
    }
}
