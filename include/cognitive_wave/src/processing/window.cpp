#include <cmath>
#include <numbers>

#include <cognitive_wave/processing/window.hpp>

#include "detail/checks.hpp"

namespace cognitive::wave {
    namespace {
        std::vector<float> coefficients(window_type type, std::size_t length) {
            std::vector<float> w(length, 1.0f);
            if (length < 2 || type == window_type::rectangular) return w;
            const double last = static_cast<double>(length - 1);
            for (std::size_t n = 0; n < length; ++n) {
                const double r = static_cast<double>(n) / last;
                const double c = std::cos(2.0 * std::numbers::pi * r);
                double v = 1.0;
                switch (type) {
                    case window_type::hann:     v = 0.5 - 0.5 * c; break;
                    case window_type::hamming:  v = 0.54 - 0.46 * c; break;
                    case window_type::blackman: v = 0.42 - 0.5 * c + 0.08 * std::cos(4.0 * std::numbers::pi * r); break;
                    case window_type::bartlett: v = 1.0 - std::fabs(2.0 * r - 1.0); break;
                    case window_type::rectangular: break;
                }
                w[n] = static_cast<float>(v);
            }
            return w;
        }
    }

    tensor<float> window_values(window_type type, std::size_t length) {
        if (length == 0) log::raise<log::code::signal_parameter>("window_values()", "length", length);
        const std::vector<float> w = coefficients(type, length);
        return tensor<float>::from_flat({length}, w);
    }

    signal window(const signal& input, window_type type) {
        const std::vector<float> w = coefficients(type, input.frames());
        std::vector<float> x = input.to_vector();
        for (std::size_t f = 0, i = 0; f < input.frames(); ++f) {
            for (std::size_t c = 0; c < input.channels(); ++c, ++i) x[i] *= w[f];
        }
        return detail::make_like(input, x, input.channels());
    }

    signal& window_inplace(signal& input, window_type type) { return detail::store(input, window(input, type)); }
}
