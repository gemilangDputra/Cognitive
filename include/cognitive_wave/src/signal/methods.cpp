#include <cognitive_wave/processing/amplitude.hpp>
#include <cognitive_wave/processing/mix.hpp>
#include <cognitive_wave/processing/resize.hpp>
#include <cognitive_wave/processing/time.hpp>
#include <cognitive_wave/processing/window.hpp>

// The member forms of the operations: each one calls the free function with `*this`.

namespace cognitive::wave {
    signal signal::normalize(float peak) const { return wave::normalize(*this, peak); }
    signal signal::rescale(float lo, float hi) const { return wave::rescale(*this, lo, hi); }
    signal signal::shift(std::ptrdiff_t offset, float fill) const { return wave::shift(*this, offset, fill); }
    signal signal::reverse() const { return wave::reverse(*this); }
    signal signal::pad(std::size_t before, std::size_t after, float value) const {
        return wave::pad(*this, before, after, value);
    }
    signal signal::crop(std::size_t start, std::size_t length) const { return wave::crop(*this, start, length); }
    signal signal::window(window_type type) const { return wave::window(*this, type); }
    signal signal::mix(const signal& other, float gain, float other_gain) const {
        return wave::mix(*this, other, gain, other_gain);
    }

    signal& signal::normalize_inplace(float peak) { return wave::normalize_inplace(*this, peak); }
    signal& signal::rescale_inplace(float lo, float hi) { return wave::rescale_inplace(*this, lo, hi); }
    signal& signal::shift_inplace(std::ptrdiff_t offset, float fill) {
        return wave::shift_inplace(*this, offset, fill);
    }
    signal& signal::reverse_inplace() { return wave::reverse_inplace(*this); }
    signal& signal::window_inplace(window_type type) { return wave::window_inplace(*this, type); }
}
