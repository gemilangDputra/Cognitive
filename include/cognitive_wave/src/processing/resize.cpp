#include <algorithm>
#include <limits>

#include <cognitive_wave/processing/resize.hpp>

#include "detail/checks.hpp"

namespace cognitive::wave {
    signal pad(const signal& input, std::size_t before, std::size_t after, float value) {
        const std::size_t channels = input.channels();
        const std::size_t limit = std::numeric_limits<std::size_t>::max() / channels - input.frames();
        if (before > limit || after > limit - before) {
            log::raise<log::code::signal_parameter>("pad()", "padding (too large)", before);
        }
        const std::vector<float> x = input.to_vector();
        std::vector<float> out((before + input.frames() + after) * channels, value);
        std::copy(x.begin(), x.end(), out.begin() + before * channels);
        return detail::make_like(input, out, channels);
    }

    signal crop(const signal& input, std::size_t start, std::size_t length) {
        if (length == 0 || start >= input.frames() || length > input.frames() - start) {
            log::raise<log::code::signal_region>("crop()", start, length, input.frames());
        }
        const std::size_t channels = input.channels();
        const std::vector<float> x = input.to_vector();
        const std::vector<float> out(x.begin() + start * channels, x.begin() + (start + length) * channels);
        return detail::make_like(input, out, channels);
    }
}
