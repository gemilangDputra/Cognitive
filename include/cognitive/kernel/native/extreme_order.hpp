#pragma once

#include <limits>

#include <cognitive/properties/numeric_traits.hpp>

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
        return properties::is_nan(x);
    }

    /// Whether `candidate` takes over from `best`; `better(candidate, best)` is the ordinary comparison.
    template<class T, class Better>
    constexpr bool extreme_replaces(const T& candidate, const T& best, Better better) {
        if (properties::is_nan(best)) return false;       // a NaN already won: the first one stays
        if (properties::is_nan(candidate)) return true;
        return better(candidate, best);
    }
}
