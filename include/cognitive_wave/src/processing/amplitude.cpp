#include <algorithm>

#include <cognitive_wave/processing/amplitude.hpp>

#include "detail/checks.hpp"

namespace cognitive::wave {
    signal normalize(const signal& input, float peak) {
        if (!(std::isfinite(peak) && peak > 0.0f)) {
            log::raise<log::code::signal_parameter>("normalize()", "peak", peak);
        }
        std::vector<float> x = input.to_vector();
        detail::require_finite(x, "normalize()");
        float largest = 0.0f;
        for (float v : x) largest = std::max(largest, std::fabs(v));
        if (largest == 0.0f) {
            log::warn<log::code::signal_flat>("normalize()", "silent");
        } else {
            // Divide first: `peak / largest` overflows for very small signals.
            for (float& v : x) v = (v / largest) * peak;
        }
        return detail::make_like(input, x, input.channels());
    }

    signal rescale(const signal& input, float new_min, float new_max) {
        if (!(std::isfinite(new_min) && std::isfinite(new_max) && new_min <= new_max)) {
            log::raise<log::code::signal_parameter>("rescale()", "range maximum", new_max);
        }
        std::vector<float> x = input.to_vector();
        detail::require_finite(x, "rescale()");
        const auto [lo_it, hi_it] = std::minmax_element(x.begin(), x.end());
        const double lo = *lo_it, hi = *hi_it;
        if (lo == hi) {
            log::warn<log::code::signal_flat>("rescale()", "constant");
            std::fill(x.begin(), x.end(), static_cast<float>((double(new_min) + new_max) / 2.0));
        } else {
            const double scale = (double(new_max) - new_min) / (hi - lo);
            for (float& v : x) v = static_cast<float>(new_min + (v - lo) * scale);
        }
        return detail::make_like(input, x, input.channels());
    }

    signal& normalize_inplace(signal& input, float peak) { return detail::store(input, normalize(input, peak)); }
    signal& rescale_inplace(signal& input, float new_min, float new_max) {
        return detail::store(input, rescale(input, new_min, new_max));
    }
}
