#pragma once

#include <cmath>
#include <concepts>
#include <limits>

/**
 * @file det_product.hpp
 * @brief The product of the pivots of an LU factorisation, with over- and underflow reported instead of lost.
 *
 * A determinant is a product of up to `n` numbers, and the running product can leave the range of the element
 * type even when the final value is fine (`1e200 * 1e200 * 1e-200`) or when it is not (`1e200 * 1e200`).
 * `scaled_product` keeps the running value as `mantissa * 2^exponent`, so no step can overflow, and decides
 * at the end: a value that does not fit is `overflow`, a nonzero product that would be zero or subnormal is
 * `underflow`. An exactly zero factor makes the determinant 0, which is a valid answer (a singular matrix).
 *
 * The status codes are what a linalg kernel's `det(n, a, out)` returns: 0 when `out` holds the determinant.
 */

namespace cognitive::backend {
    enum class det_status : int { ok = 0, overflow = 1, underflow = 2 };

    template<std::floating_point T>
    class scaled_product {
    public:
        void multiply(T factor) {
            if (!std::isfinite(factor)) { invalid_ = true; return; }   // a pivot that overflowed during elimination
            if (factor == T{}) { zero_ = true; return; }
            int e = 0;
            const T m = std::frexp(factor, &e);
            exponent_ += e;
            mantissa_ *= m;
            int e2 = 0;
            mantissa_ = std::frexp(mantissa_, &e2);                    // back into [0.5, 1)
            exponent_ += e2;
        }

        /// Writes the product to `out` and returns `ok`, or returns `overflow` / `underflow` (`out` is then 0).
        det_status finish(T& out) const {
            out = T{};
            if (invalid_) return det_status::overflow;
            if (zero_) return det_status::ok;
            // value = mantissa * 2^exponent, |mantissa| in [0.5, 1): it is finite iff exponent <= max_exponent
            // and normal (not zero or subnormal) iff exponent >= min_exponent
            if (exponent_ > std::numeric_limits<T>::max_exponent) return det_status::overflow;
            if (exponent_ < std::numeric_limits<T>::min_exponent) return det_status::underflow;
            out = std::ldexp(mantissa_, static_cast<int>(exponent_));
            return det_status::ok;
        }

    private:
        T mantissa_{1};
        long long exponent_ = 0;
        bool zero_ = false;
        bool invalid_ = false;
    };
}
