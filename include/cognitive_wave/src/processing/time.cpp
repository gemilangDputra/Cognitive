#include <algorithm>

#include <cognitive_wave/processing/time.hpp>

#include "detail/checks.hpp"

namespace cognitive::wave {
    signal shift(const signal& input, std::ptrdiff_t offset, float fill) {
        const std::size_t channels = input.channels();
        const std::size_t frames = input.frames();
        const std::vector<float> x = input.to_vector();
        std::vector<float> out(x.size(), fill);
        // Unsigned negation is defined for every value, including the most negative one.
        const std::size_t distance = offset < 0 ? std::size_t{0} - static_cast<std::size_t>(offset)
                                                : static_cast<std::size_t>(offset);
        if (distance < frames) {
            const std::size_t count = (frames - distance) * channels;
            const std::size_t skip = distance * channels;
            std::copy_n(x.begin() + (offset < 0 ? skip : 0), count, out.begin() + (offset < 0 ? 0 : skip));
        }
        return detail::make_like(input, out, channels);
    }

    signal reverse(const signal& input) {
        const std::size_t channels = input.channels();
        const std::size_t frames = input.frames();
        const std::vector<float> x = input.to_vector();
        std::vector<float> out(x.size());
        for (std::size_t f = 0; f < frames; ++f) {
            std::copy_n(x.begin() + (frames - 1 - f) * channels, channels, out.begin() + f * channels);
        }
        return detail::make_like(input, out, channels);
    }

    signal& shift_inplace(signal& input, std::ptrdiff_t offset, float fill) {
        return detail::store(input, shift(input, offset, fill));
    }
    signal& reverse_inplace(signal& input) { return detail::store(input, reverse(input)); }
}
